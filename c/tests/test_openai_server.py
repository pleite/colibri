import io
import json
import os
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

from openai_server import (APIError, APIServer, ClientCancelled, END, ErgoEngine,
                           GenerationScheduler, detect_engine_for_model, ergo_generation_options,
                           generation_options, read_engine_turn, render_chat,
                           render_chat_jinja, load_jinja_chat_template, serve)


class FakeEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, maximum, temperature, top_p, on_text, cache_slot=0, top_k=0, seed=0, min_p=0.0):
        self.calls.append((prompt, maximum, temperature, top_p, cache_slot, top_k, seed, min_p))
        on_text("Hé")
        on_text("llo")
        return {"prompt_tokens": 7, "completion_tokens": 2, "length_limited": False}


class BlockingEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def generate(self, prompt, maximum, temperature, top_p, on_text, cache_slot=0, top_k=0, seed=0, min_p=0.0):
        self.entered.set()
        self.release.wait(2)
        return super().generate(prompt, maximum, temperature, top_p, on_text, cache_slot,
                                top_k=top_k, seed=seed, min_p=min_p)


class TemplateTest(unittest.TestCase):
    def test_renders_text_subset_of_official_template(self):
        prompt = render_chat([
            {"role": "system", "content": "System"},
            {"role": "developer", "content": "Developer"},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "assistant", "content": " Hello "},
            {"role": "user", "content": "Again"},
        ])
        self.assertEqual(
            prompt,
            "[gMASK]<sop><|system|>System<|system|>Developer<|user|>Hi"
            "<|assistant|><think></think>Hello<|user|>Again"
            "<|assistant|><think></think>",
        )

    def test_renders_multimodal_placeholders(self):
        prompt = render_chat([{"role": "user", "content": [
            {"type": "text", "text": "Hi"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "audio_url", "audio_url": {"url": "y"}},
        ]}])
        self.assertIn("Hi", prompt)
        self.assertIn("[image]", prompt)
        self.assertIn("[audio]", prompt)

    def test_jinja_chat_template_renders_messages_and_generation_prompt(self):
        template = (
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        prompt = render_chat_jinja(template, [
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": "Hi"},
        ])
        self.assertIn("<|im_start|>system\nYou are Hermes.<|im_end|>", prompt)
        self.assertIn("<|im_start|>user\nHi<|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_jinja_chat_template_reports_render_errors(self):
        with self.assertRaises(APIError) as ctx:
            render_chat_jinja("{% for m in messages %}{{ m.missing() }}{% endfor %}",
                              [{"role": "user", "content": "Hi"}])
        self.assertEqual(ctx.exception.status, 400)

    def test_load_jinja_chat_template_missing_returns_none(self):
        self.assertIsNone(load_jinja_chat_template("/nonexistent-model-dir"))

    def test_renders_thinking_prefix(self):
        self.assertEqual(
            render_chat([{"role": "user", "content": "Hi"}], True, "high"),
            "[gMASK]<sop><|system|>Reasoning Effort: High<|user|>Hi<|assistant|><think>",
        )

    def test_validates_generation_limits(self):
        self.assertEqual(generation_options({"max_tokens": 4, "temperature": 0, "top_p": 1, "top_k": 8, "seed": 7}, 8),
                         (4, 0.0, 1.0, 8, 7, None, 0.0))
        with self.assertRaises(APIError):
            generation_options({"max_tokens": 9}, 8)
        self.assertEqual(generation_options({"temperature": None, "top_p": None}, 8),
                         (8, 0.7, 0.9, 0, 0, None, 0.0))
        self.assertEqual(generation_options({"logprobs": True, "response_format": {"type": "json_object"}}, 8),
                         (8, 0.7, 0.9, 0, 0, 5, 0.0))
        self.assertEqual(generation_options({"min_p": 0.25}, 8), (8, 0.7, 0.9, 0, 0, None, 0.25))
        with self.assertRaises(APIError):
            generation_options({"top_k": -1}, 8)
        with self.assertRaises(APIError):
            generation_options({"seed": -1}, 8)


class ErgoGenerationOptionsTest(unittest.TestCase):
    def test_caps_only_standalone_greetings_at_verified_complete_answer(self):
        body = {
            "messages": [{"role": "user", "content": "  HELLO! "}],
            "max_completion_tokens": 512,
        }
        self.assertEqual(ergo_generation_options(body, 1024),
                         (8, 0.0, 1.0, 0, 0, None, 0.0))

        body["max_completion_tokens"] = 5
        self.assertEqual(ergo_generation_options(body, 1024)[0], 5)

        body["max_completion_tokens"] = 512
        body["messages"] = [{"role": "user", "content": "Hello, can you help?"}]
        self.assertEqual(ergo_generation_options(body, 1024)[0], 512)
        body["messages"] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Hello"},
        ]
        self.assertEqual(ergo_generation_options(body, 1024)[0], 512)


class ProtocolTest(unittest.TestCase):
    def test_reads_payload_and_extended_status(self):
        stream = io.BytesIO(b"hello" + END + b"STAT 2 3.5 44 1.2 7 1\n")
        chunks = []
        stats = read_engine_turn(stream, END, chunks.append)
        self.assertEqual(b"".join(chunks), b"hello")
        self.assertEqual(stats["prompt_tokens"], 7)
        self.assertTrue(stats["length_limited"])

    def test_rejects_invalid_kv_pool_before_engine_start(self):
        with self.assertRaisesRegex(ValueError, "kv_slots"):
            serve("/missing", kv_slots=0)


class RoutingTest(unittest.TestCase):
    def test_ergo_auto_route_and_explicit_engine_override(self):
        with tempfile.TemporaryDirectory() as model_dir:
            config = Path(model_dir) / "config.json"
            config.write_text(json.dumps({"model_type": "ergo"}), encoding="utf-8")
            expected = (Path(__file__).resolve().parents[1] / "build" / "ergo-rocm10"
                        / "ergo_ejwf_mxfp4_server_rocm10")
            self.assertEqual(detect_engine_for_model(model_dir), expected)
            with patch.dict(os.environ, {"ERGO_EJWF_MXFP4_SERVER": "env-worker"}):
                self.assertEqual(detect_engine_for_model(model_dir), Path("env-worker"))
                self.assertEqual(detect_engine_for_model(model_dir, "custom-worker"),
                                 Path("custom-worker"))
            config.write_text(json.dumps({"model_type": "qwen3.5"}), encoding="utf-8")
            self.assertEqual(detect_engine_for_model(model_dir).name, "qwen35_moe")
            config.write_text(json.dumps({"model_type": "glm"}), encoding="utf-8")
            self.assertEqual(detect_engine_for_model(model_dir).name, "glm")

    def test_serve_forces_ergo_single_slot_and_enforces_context_ceiling(self):
        with tempfile.TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text(
                json.dumps({"model_type": "ergo"}), encoding="utf-8")
            with patch("openai_server.ErgoEngine") as runtime, \
                    patch("openai_server.APIServer") as api_server:
                runtime.MAX_CONTEXT_LIMIT = 65536
                serve(model_dir, engine="custom-worker", kv_slots=12, context_window=4096)
            self.assertEqual(runtime.call_args.args[0], Path("custom-worker"))
            self.assertEqual(api_server.call_args.args[8], 1)
            with self.assertRaisesRegex(ValueError, "context_window"):
                serve(model_dir, context_window=65537)


class FakeTokenizer:
    def __init__(self):
        self.template_call = None
        self.template_result = [1, 2]

    def apply_chat_template(self, messages, **kwargs):
        self.template_call = (messages, kwargs)
        return self.template_result

    @staticmethod
    def convert_tokens_to_ids(token):
        return {"<ctrl1>": 8, "<ctrl2>": 9}.get(token)

    def decode(self, ids, **kwargs):
        decoded = {
            (31,): "\ufffd",
            (31, 32): "é",
            (31, 32, 33): "é日",
            (31, 32, 33, 34): "é日本",
            (31, 32, 33, 34, 35): "é日本語!",
            (41,): "a",
            (41, 42): "ab",
            (41, 42, 43): "abc",
            (51,): "r",
            (51, 52): "reason",
            (53,): "An",
            (53, 54): "Answer",
        }
        return decoded.get(tuple(ids), "")


class FakeStdin:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self, output):
        self.stdin = FakeStdin()
        self.stdout = io.BytesIO(output)
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9


class ErgoEngineTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        with open(f"{self.tempdir.name}/generation_config.json", "w", encoding="utf-8") as file:
            json.dump({"eos_token_id": [99]}, file)
        self.tokenizer = FakeTokenizer()
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        self.tempdir.cleanup()

    def make_engine(self, transcript, context_limit=65536):
        def factory(argv, **kwargs):
            self.assertEqual(argv, ["worker", self.tempdir.name, str(min(context_limit, 65536))])
            process = FakeProcess(transcript)
            self.processes.append(process)
            return process

        engine = ErgoEngine("worker", self.tempdir.name, context_limit=context_limit,
                            max_output_tokens=16, tokenizer=self.tokenizer,
                            process_factory=factory)
        return engine, self.processes[-1]

    @staticmethod
    def transcript(tokens, done, ready=b"READY 65536 100\n"):
        prefill_ns = done.decode("ascii").split()[2]
        return ready + f"PREFILL {prefill_ns}\n".encode() + b"".join(
            f"TOKEN {token} {index}\n".encode() for index, token in enumerate(tokens)) + done

    def test_ready_template_exact_request_live_utf8_and_done_stats(self):
        tokens = [31, 32, 33, 34, 35, 99]
        output = self.transcript(tokens, b"DONE 6 2000000 8000000 ok 1\n")
        engine, process = self.make_engine(output)
        messages = [{"role": "user", "content": "Hi"}]
        self.assertEqual(engine.prepare_chat(messages, True, "high"), [1, 2])
        self.assertEqual(self.tokenizer.template_call,
                         (messages, {"tokenize": True, "add_generation_prompt": True,
                                     "enable_thinking": True, "reasoning_effort": "high"}))
        chunks = []
        stats = engine.generate([7, 8], 6, chunks.append)
        frame = (b"REQ 2 6 1\n" + struct.pack("<2I", 7, 8) + struct.pack("<1I", 99)
                 + b"CONTINUE\n" * 6)
        self.assertEqual(b"".join(process.stdin.writes), frame)
        self.assertEqual("".join(chunks), "é日本語!")
        self.assertEqual(chunks[:2], ["é", "日"])
        self.assertNotIn("\ufffd", "".join(chunks))
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(stats["prompt_tokens"], 2)
        self.assertEqual(stats["completion_tokens"], 6)
        self.assertFalse(stats["length_limited"])
        self.assertFalse(stats["cancelled"])
        self.assertEqual(stats["prefill_boundary_ms"], 2.0)
        self.assertEqual(stats["engine_total_ms"], 8.0)
        self.assertEqual(stats["tokens_per_second"], 1000.0)
        engine.close()

    def test_prefill_frame_is_required_before_first_token_and_reports_progress(self):
        output = self.transcript([41, 42], b"DONE 2 1234000 3000000 ok 0\n")
        engine, _ = self.make_engine(output)
        progress = []
        engine.generate([1], 3, lambda _: None,
                        progress_callback=lambda prefill, count: progress.append((prefill, count)))
        self.assertEqual(progress, [(1.234, 0), (1.234, 1), (1.234, 2)])
        engine.close()

        engine, process = self.make_engine(b"READY 65536 100\nTOKEN 41 0\n")
        with self.assertRaisesRegex(RuntimeError, "TOKEN before PREFILL"):
            engine.generate([1], 3, lambda _: None)
        self.assertTrue(process.terminated)

        mismatched = (b"READY 65536 100\nPREFILL 1\nTOKEN 41 0\n"
                      b"DONE 1 2 3 ok 0\n")
        engine, process = self.make_engine(mismatched)
        with self.assertRaisesRegex(RuntimeError, "DONE"):
            engine.generate([1], 3, lambda _: None)
        self.assertTrue(process.terminated)

    def test_c_worker_places_prefill_frame_immediately_before_first_token(self):
        source = (Path(__file__).resolve().parents[1] / "tools" /
                  "ergo_ejwf_mxfp4_server.c").read_text(encoding="utf-8")
        guard = source.rfind("if (!state->prefill_sent)", 0,
                             source.index('fprintf(stdout, "PREFILL %"'))
        first_frame = source.index('fprintf(stdout, "PREFILL %"')
        token_frame = source.index('fprintf(stdout, "TOKEN %"')
        self.assertLess(first_frame, token_frame)
        self.assertGreaterEqual(guard, 0)
        self.assertIn("state->prefill_boundary_ns -\n                    state->inference_start_ns",
                      source[first_frame:token_frame])

    def test_prepare_chat_extracts_input_ids_from_mapping_results(self):
        engine, _ = self.make_engine(b"READY 65536 100" + bytes([10]))
        messages = [{"role": "user", "content": "Hi"}]
        for result in ({"input_ids": [1, 2], "attention_mask": [1, 1]},
                       {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}):
            with self.subTest(result=result):
                self.tokenizer.template_result = result
                self.assertEqual(engine.prepare_chat(messages), [1, 2])
        engine.close()

    def test_ergo_prompt_side_reasoning_channel_and_both_eos_ids(self):
        with open(f"{self.tempdir.name}/generation_config.json", "w", encoding="utf-8") as file:
            json.dump({"eos_token_id": [1, 248]}, file)
        for eos_id in (1, 248):
            with self.subTest(eos_id=eos_id):
                output = self.transcript(
                    [51, 52, 9, 53, 54, eos_id],
                    b"DONE 6 2000000 8000000 ok 1\n",
                    ready=b"READY 65536 300\n")
                engine, _ = self.make_engine(output)
                content, reasoning = [], []
                stats = engine.generate([7, 8], 6, content.append,
                                        on_reasoning=reasoning.append)
                self.assertEqual("".join(reasoning), "reason")
                self.assertEqual("".join(content), "Answer")
                self.assertEqual(stats["completion_tokens"], 6)
                self.assertFalse(stats["length_limited"])
                self.assertFalse(stats["cancelled"])
                engine.close()

    def test_context_overflow_is_rejected_before_any_request_write(self):
        engine, process = self.make_engine(b"READY 4 100\n", context_limit=4)
        with self.assertRaisesRegex(APIError, "context limit"):
            engine.generate([1, 2, 3], 2, lambda _: None)
        self.assertEqual(process.stdin.writes, [])
        engine.close()

    def test_rejects_malformed_token_sequence_and_done_frame(self):
        engine, process = self.make_engine(b"READY 65536 100\nTOKEN 31 1\n")
        with self.assertRaisesRegex(RuntimeError, "TOKEN before PREFILL"):
            engine.generate([1], 3, lambda _: None)
        self.assertTrue(process.terminated)

        bad_done = self.transcript([31], b"DONE 2 1 2 ok 0\n")
        engine, process = self.make_engine(bad_done)
        with self.assertRaisesRegex(RuntimeError, "DONE"):
            engine.generate([1], 3, lambda _: None)
        self.assertTrue(process.terminated)

    def test_callback_exception_sends_cancel_and_drains_done(self):
        output = self.transcript([41, 42, 43], b"DONE 3 100 400 cancelled 0\n")
        engine, process = self.make_engine(output)

        def fail(_text):
            raise ValueError("client callback failed")

        with self.assertRaisesRegex(ValueError, "client callback failed"):
            engine.generate([1], 4, fail)
        expected = (b"REQ 1 4 1\n" + struct.pack("<1I", 1) + struct.pack("<1I", 99)
                    + b"CONTINUE\nCONTINUE\nCANCEL\n")
        self.assertEqual(b"".join(process.stdin.writes), expected)
        self.assertEqual(process.stdout.tell(), len(output))
        self.assertFalse(process.terminated)
        engine.close()

    def test_close_closes_stdin_and_terminates_only_if_needed(self):
        engine, process = self.make_engine(b"READY 65536 100\n")
        engine.close()
        self.assertTrue(process.stdin.closed)
        self.assertFalse(process.terminated)
        self.assertEqual(process.returncode, 0)
        engine.close()

    def test_rejects_empty_and_multimodal_chat(self):
        engine, _ = self.make_engine(b"READY 65536 100\n")
        with self.assertRaisesRegex(APIError, "non-empty"):
            engine.prepare_chat([])
        with self.assertRaisesRegex(APIError, "multimodal"):
            engine.prepare_chat([{"role": "user", "content": [
                {"type": "image_url", "image_url": "x"}]}])
        engine.close()


class SchedulerTest(unittest.TestCase):
    def test_rejects_when_waiting_queue_is_full(self):
        scheduler = GenerationScheduler(max_queue=0, queue_timeout=1)
        with scheduler.admit():
            with self.assertRaises(APIError) as caught:
                with scheduler.admit():
                    pass
        self.assertEqual(caught.exception.status, 429)
        self.assertEqual(caught.exception.code, "queue_full")
        self.assertEqual(scheduler.snapshot()["rejected"], 1)

    def test_times_out_and_cancels_queued_requests(self):
        scheduler = GenerationScheduler(max_queue=2, queue_timeout=0.02)
        with scheduler.admit():
            with self.assertRaises(APIError) as timed_out:
                with scheduler.admit():
                    pass
            with self.assertRaises(ClientCancelled):
                with scheduler.admit(lambda: True):
                    pass
        stats = scheduler.snapshot()
        self.assertEqual(timed_out.exception.code, "queue_timeout")
        self.assertEqual(stats["timed_out"], 1)
        self.assertEqual(stats["cancelled"], 1)

    def test_admits_waiters_in_fifo_order(self):
        scheduler = GenerationScheduler(max_queue=2, queue_timeout=1)
        entered = threading.Event()
        release = threading.Event()
        order = []

        def run(name, block=False):
            with scheduler.admit():
                order.append(name)
                if block:
                    entered.set()
                    release.wait(1)

        first = threading.Thread(target=run, args=("first", True))
        second = threading.Thread(target=run, args=("second",))
        third = threading.Thread(target=run, args=("third",))
        first.start(); entered.wait(1)
        second.start()
        for _ in range(100):
            if scheduler.snapshot()["queued"] == 1: break
            threading.Event().wait(0.005)
        third.start()
        for _ in range(100):
            if scheduler.snapshot()["queued"] == 2: break
            threading.Event().wait(0.005)
        release.set()
        first.join(1); second.join(1); third.join(1)
        self.assertEqual(order, ["first", "second", "third"])
        self.assertEqual(scheduler.snapshot()["completed"], 3)

    def test_close_rejects_waiters(self):
        scheduler = GenerationScheduler(max_queue=1, queue_timeout=1)
        entered = threading.Event()
        release = threading.Event()
        errors = []

        def active():
            with scheduler.admit():
                entered.set(); release.wait(1)

        def waiting():
            try:
                with scheduler.admit(): pass
            except APIError as error:
                errors.append(error.code)

        first = threading.Thread(target=active); first.start(); entered.wait(1)
        second = threading.Thread(target=waiting); second.start()
        scheduler.close(); release.set(); first.join(1); second.join(1)
        self.assertEqual(errors, ["scheduler_closed"])


class HTTPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FakeEngine()
        cls.server = APIServer(("127.0.0.1", 0),cls.engine,"test-model","secret",16,kv_slots=2)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.scheduler.close()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self, path, body=None, key="secret"):
        headers = {"Authorization": f"Bearer {key}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        return urlopen(Request(self.base + path, data=data, headers=headers), timeout=2)

    def test_lists_models_and_checks_auth(self):
        with self.request("/v1/models") as response:
            self.assertEqual(json.load(response)["data"][0]["id"], "test-model")
        with self.assertRaises(HTTPError) as caught:
            self.request("/v1/models", key="wrong")
        self.assertEqual(caught.exception.code, 401)

    def test_health_reports_scheduler_and_kv_slots(self):
        with self.request("/health") as response:
            health = json.load(response)
            scheduler = health["scheduler"]
        self.assertEqual(scheduler["max_queue"], 8)
        self.assertIn("queued", scheduler)
        self.assertEqual(health["kv_slots"], 2)

    def test_browser_preflight(self):
        request = Request(self.base + "/v1/chat/completions", method="OPTIONS", headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        })
        with urlopen(request, timeout=2) as response:
            self.assertEqual(response.status, 204)
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], "http://localhost:5173")
            self.assertIn("Authorization", response.headers["Access-Control-Allow-Headers"])

    def test_chat_completion(self):
        with self.request("/v1/chat/completions", {
            "model": "test-model", "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4, "cache_slot": 1,
        }) as response:
            body = json.load(response)
            queue_wait = response.headers.get("x-colibri-queue-wait-ms")
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "Héllo")
        self.assertEqual(body["usage"], {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9})
        self.assertIsNotNone(queue_wait)
        self.assertIn("<|user|>Hi<|assistant|><think></think>", self.engine.calls[-1][0])
        self.assertEqual(self.engine.calls[-1][4], 1)

    def test_rejects_invalid_cache_slot(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/v1/chat/completions", {
                "model": "test-model", "messages": [{"role": "user", "content": "Hi"}],
                "cache_slot": 2,
            })
        self.assertEqual(caught.exception.code, 400)

    def test_streaming_chat_completion(self):
        with self.request("/v1/chat/completions", {
            "model": "test-model", "messages": [{"role": "user", "content": "Hi"}],
            "stream": True, "stream_options": {"include_usage": True},
        }) as response:
            stream = response.read().decode()
        self.assertIn('\"delta\":{\"role\":\"assistant\",\"content\":\"\"}', stream)
        self.assertIn('\"object\":\"chat.completion.chunk\"', stream)
        self.assertIn('\"content\":\"Hé\"', stream)
        self.assertIn('\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}', stream)
        self.assertTrue(stream.endswith("data: [DONE]\n\n"))

    def test_legacy_completion(self):
        with self.request("/v1/completions", {
            "model": "test-model", "prompt": "Complete me", "temperature": 0,
        }) as response:
            body = json.load(response)
        self.assertEqual(body["object"], "text_completion")
        self.assertEqual(body["choices"][0]["text"], "Héllo")
        self.assertEqual(self.engine.calls[-1][0], "Complete me")

    def test_rejects_invalid_stream_options(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/v1/chat/completions", {
                "model": "test-model", "messages": [{"role": "user", "content": "Hi"}],
                "stream": True, "stream_options": "usage",
            })
        self.assertEqual(caught.exception.code, 400)


class SessionHTTPTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.database = Path(self.tempdir.name) / "state" / "sessions.sqlite3"
        self.start_server(api_key="secret")

    def start_server(self, api_key):
        self.server = APIServer(("127.0.0.1", 0), FakeEngine(), "test-model", api_key,
                                sessions_db=self.database)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def stop_server(self):
        self.server.scheduler.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def tearDown(self):
        self.stop_server()
        self.tempdir.cleanup()

    def request(self, method, path, body=None, key="secret", headers=None):
        data = None if body is None else json.dumps(body).encode()
        request_headers = dict(headers or {})
        if key is not None:
            request_headers["Authorization"] = f"Bearer {key}"
        if data is not None:
            request_headers["Content-Type"] = "application/json"
        return urlopen(Request(self.base + path, data=data, headers=request_headers,
                               method=method), timeout=2)

    def test_create_read_update_and_clear(self):
        with self.request("POST", "/v1/sessions", headers={
                "Origin": "http://localhost:5173"}) as response:
            self.assertEqual(response.status, 201)
            created = json.load(response)
            cookie = response.headers["Set-Cookie"]
            self.assertEqual(response.headers["Access-Control-Allow-Origin"],
                             "http://localhost:5173")
            self.assertEqual(response.headers["Access-Control-Allow-Credentials"], "true")
        self.assertRegex(cookie, r"^colibri_session=[0-9a-f-]{36}; Max-Age=31536000; "
                                 r"HttpOnly; SameSite=Lax; Path=/v1$")
        self.assertRegex(created["id"],
                         r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        self.assertEqual(created["messages"], [])
        self.assertEqual(created["generation"]["status"], "idle")
        self.assertEqual(created["generation"]["metrics"], {})
        self.assertIsNone(created["generation"]["finish_reason"])
        self.assertIsInstance(created["generation"]["updated_at"], (int, float))
        with self.request("GET", f"/v1/sessions/{created['id']}", headers={
                "Origin": "https://unlisted.example"}) as response:
            self.assertNotIn("Access-Control-Allow-Origin", response.headers)
            self.assertNotIn("Access-Control-Allow-Credentials", response.headers)
            self.assertEqual(response.headers["Set-Cookie"].split(";", 1)[0],
                             f"colibri_session={created['id']}")

        messages = [{"id": "m1", "role": "user", "content": "Hi", "ignored": True},
                    {"id": "m2", "role": "assistant", "content": "Hello",
                     "reasoningContent": "Let me think"},
                    {"id": "m3", "role": "assistant", "content": "Next",
                     "reasoning_content": "Prompt-side reasoning"}]
        with self.request("POST", f"/v1/sessions/{created['id']}",
                          {"messages": messages}) as response:
            self.assertEqual(response.headers["Set-Cookie"].split(";", 1)[0],
                             f"colibri_session={created['id']}")
            updated = json.load(response)
            self.assertEqual(updated["id"], created["id"])
            self.assertEqual(updated["messages"], [
                {"id": "m1", "role": "user", "content": "Hi"},
                {"id": "m2", "role": "assistant", "content": "Hello",
                 "reasoningContent": "Let me think"},
                {"id": "m3", "role": "assistant", "content": "Next",
                 "reasoningContent": "Prompt-side reasoning"}])
            self.assertEqual(updated["generation"]["status"], "idle")
        with self.request("GET", f"/v1/sessions/{created['id']}") as response:
            restored_messages = json.load(response)["messages"]
        self.assertEqual(restored_messages[1]["reasoningContent"], "Let me think")
        self.assertEqual(restored_messages[2]["reasoningContent"], "Prompt-side reasoning")
        with self.request("POST", f"/v1/sessions/{created['id']}", {"messages": []}) as response:
            self.assertEqual(json.load(response)["messages"], [])
        with self.request("GET", f"/v1/sessions/{created['id']}") as response:
            self.assertEqual(json.load(response)["messages"], [])

    def test_begin_generation_normalizes_prompt_reasoning_without_duplicate_history(self):
        with self.request("POST", "/v1/sessions", {}) as response:
            session_id = json.load(response)["id"]
        saved = [
            {"id": "u1", "role": "user", "content": "First question"},
            {"id": "a1", "role": "assistant", "content": "First answer",
             "reasoningContent": "First reasoning"},
        ]
        self.assertTrue(self.server.sessions.replace(session_id, saved))
        incoming = [
            {"id": "u1", "role": "user", "content": "First question"},
            {"id": "a1", "role": "assistant", "content": "First answer",
             "reasoning_content": "First reasoning"},
            {"id": "u2", "role": "user", "content": "Follow-up"},
        ]
        self.assertTrue(self.server.sessions.begin_generation(session_id, incoming))
        stored = self.server.sessions.get(session_id)["messages"]
        self.assertEqual(len(stored), 4)
        self.assertEqual([message["id"] for message in stored[:3]], ["u1", "a1", "u2"])
        self.assertTrue(stored[-1]["id"].startswith("generation-"))
        self.assertEqual(stored[1]["reasoningContent"], "First reasoning")
        self.assertEqual(stored[2]["content"], "Follow-up")
        self.assertEqual(stored[-1]["role"], "assistant")

    def test_clear_is_rejected_while_generation_is_running(self):
        with self.request("POST", "/v1/sessions", {}) as response:
            created = json.load(response)
        self.assertTrue(self.server.sessions.begin_generation(
            created["id"], [{"role": "user", "content": "Keep this prompt"}]))
        with self.assertRaises(HTTPError) as caught:
            self.request("POST", f"/v1/sessions/{created['id']}", {"messages": []})
        self.assertEqual(caught.exception.code, 409)
        self.assertEqual(json.loads(caught.exception.read())["error"]["code"],
                         "generation_in_progress")
        caught.exception.close()
        with self.request("GET", f"/v1/sessions/{created['id']}") as response:
            session = json.load(response)
        self.assertEqual(session["generation"]["status"], "running")
        self.assertEqual([message["role"] for message in session["messages"]],
                         ["user", "assistant"])
        self.assertEqual(session["messages"][0]["content"], "Keep this prompt")

    def test_rejects_bad_ids_messages_and_unknown_sessions(self):
        for path in ("/v1/sessions/not-a-uuid", "/v1/sessions/AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"):
            with self.subTest(path=path), self.assertRaises(HTTPError) as caught:
                self.request("GET", path)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
        for body in ({"messages": "not-an-array"},
                     {"messages": [{"id": "m", "role": "tool", "content": "x"}]},
                     {"messages": [{"id": "m", "role": "user", "content": 2}]},
                     {"messages": [{"id": "m", "role": "user", "content": "x",
                                    "reasoningContent": None}]},
                     {"messages": [{"role": "user", "content": "x"}]},
                     {"messages": [{"id": "m", "role": "user", "content": "x"}] * 501}):
            with self.subTest(body=body), self.assertRaises(HTTPError) as caught:
                self.request("POST", "/v1/sessions/00000000-0000-4000-8000-000000000000", body)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
        with self.assertRaises(HTTPError) as caught:
            self.request("GET", "/v1/sessions/00000000-0000-4000-8000-000000000000")
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()

    def test_persists_across_server_reopen_and_honors_optional_auth(self):
        with self.request("POST", "/v1/sessions", {}) as response:
            session_id = json.load(response)["id"]
        messages = [{"id": "saved", "role": "assistant", "content": "partial"}]
        with self.request("POST", f"/v1/sessions/{session_id}", {"messages": messages}):
            pass
        with self.assertRaises(HTTPError) as caught:
            self.request("GET", f"/v1/sessions/{session_id}", key="wrong")
        self.assertEqual(caught.exception.code, 401)
        caught.exception.close()
        self.stop_server()

        self.start_server(api_key=None)
        with self.request("GET", f"/v1/sessions/{session_id}", key=None) as response:
            self.assertEqual(json.load(response)["messages"], messages)
        self.assertEqual(self.database.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.database.parent.stat().st_mode & 0o777, 0o700)

    def test_clear_then_new_generation_starts_with_only_new_prompt(self):
        session = self.server.sessions.create()
        old_transcript = [
            {"id": "old-user", "role": "user", "content": "old prompt"},
            {"id": "old-assistant", "role": "assistant", "content": "old answer"},
        ]
        self.assertTrue(self.server.sessions.replace(session["id"], old_transcript))
        self.assertTrue(self.server.sessions.replace(session["id"], []))
        new_prompt = [{"role": "user", "content": "new prompt"}]
        self.assertTrue(self.server.sessions.begin_generation(session["id"], new_prompt))
        current = self.server.sessions.get(session["id"])
        self.assertEqual([item["role"] for item in current["messages"]], ["user", "assistant"])
        self.assertEqual(current["messages"][0]["content"], "new prompt")
        self.assertNotIn("old prompt", json.dumps(current["messages"]))
        self.assertNotIn("old answer", json.dumps(current["messages"]))

    def test_generation_updates_placeholder_in_place_without_duplicate_turns(self):
        with self.request("POST", "/v1/sessions", {}) as response:
            session_id = json.load(response)["id"]
        transcript = [
            {"id": "user-1", "role": "user", "content": "Hi"},
            {"id": "assistant-1", "role": "assistant", "content": ""},
        ]
        with self.request("POST", f"/v1/sessions/{session_id}", {"messages": transcript}):
            pass
        self.assertTrue(self.server.sessions.begin_generation(session_id, transcript[:1]))
        self.server.sessions.update_generation(session_id, "running", "Hel", "thinking",
                                               {"completion_tokens": 1})
        partial = self.server.sessions.get(session_id)
        self.assertEqual(len(partial["messages"]), 2)
        self.assertEqual(partial["messages"][-1]["id"], "assistant-1")
        self.assertEqual(partial["messages"][-1]["content"], "Hel")
        self.server.sessions.update_generation(session_id, "completed", "Hello", "thinking",
                                               {"completion_tokens": 2}, "stop")
        completed = self.server.sessions.get(session_id)
        self.assertEqual(len(completed["messages"]), 2)
        self.assertEqual(completed["messages"][-1]["id"], "assistant-1")
        self.assertEqual(completed["messages"][-1]["content"], "Hello")

        with self.request("POST", "/v1/sessions", {}) as response:
            no_placeholder_id = json.load(response)["id"]
        prompt_messages = [{"id": "user-2", "role": "user", "content": "Hello"}]
        self.assertTrue(self.server.sessions.begin_generation(no_placeholder_id, prompt_messages))
        no_placeholder = self.server.sessions.get(no_placeholder_id)
        self.assertEqual(len(no_placeholder["messages"]), 2)
        self.assertEqual(no_placeholder["messages"][-1]["role"], "assistant")
        self.assertEqual(no_placeholder["messages"][-1]["content"], "")

    def test_stale_running_generation_is_interrupted_without_losing_transcript(self):
        with self.request("POST", "/v1/sessions", {}) as response:
            session_id = json.load(response)["id"]
        messages = [{"id": "saved-user", "role": "user", "content": "Keep me"}]
        with self.request("POST", f"/v1/sessions/{session_id}", {"messages": messages}):
            pass
        self.assertTrue(self.server.sessions.begin_generation(session_id, messages))
        self.server.sessions.update_generation(session_id, "running", "partial answer", "thinking",
                                               {"completion_tokens": 2})
        self.stop_server()
        self.start_server(api_key=None)
        with self.request("GET", f"/v1/sessions/{session_id}", key=None) as response:
            session = json.load(response)
        self.assertEqual(session["generation"]["status"], "interrupted")
        self.assertEqual(session["generation"]["metrics"], {"completion_tokens": 2})
        self.assertEqual([message["content"] for message in session["messages"]],
                         ["Keep me", "partial answer"])


class FakeErgoGatewayEngine:
    max_output_tokens = 32

    def __init__(self):
        self.prepare_calls = []
        self.calls = []
        self.cancel_checks = []
        self.cancel_callbacks = []
        self.entered = None
        self.release = None

    def prepare_chat(self, messages, enable_thinking=False, reasoning_effort=None):
        self.prepare_calls.append((messages, enable_thinking, reasoning_effort))
        return [11, 12]

    def generate(self, prompt_ids, maximum, on_text, cache_slot=0, cancel_requested=None,
                 progress_callback=None, on_reasoning=None):
        was_cancelled = False
        self.calls.append((list(prompt_ids), maximum, cache_slot))
        self.cancel_callbacks.append(cancel_requested)
        if cancel_requested is not None:
            self.cancel_checks.append(cancel_requested())
        if progress_callback is not None:
            progress_callback(3.0, 0)
        if on_reasoning is not None:
            on_reasoning("thinking")
        on_text("Hi")
        if progress_callback is not None:
            progress_callback(3.0, 1)
        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            self.release.wait(3)
            if cancel_requested is not None:
                was_cancelled = bool(cancel_requested())
                self.cancel_checks.append(was_cancelled)
        return {"prompt_tokens": len(prompt_ids), "completion_tokens": 2,
                "length_limited": False, "cancelled": was_cancelled,
                "prefill_boundary_ms": 3.0,
                "engine_total_ms": 8.0, "tokens_per_second": 400.0}


class ErgoHTTPTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeErgoGatewayEngine()
        self.server = APIServer(("127.0.0.1", 0), self.engine, "ergo-test", "secret",
                                max_tokens=32, model_family="ergo", context_window=16,
                                kv_slots=1)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.scheduler.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, path, body, headers=None):
        data = None if body is None else json.dumps(body).encode()
        request_headers = {"Authorization": "Bearer secret", "Content-Type": "application/json"}
        request_headers.update(headers or {})
        method = "GET" if body is None else "POST"
        return urlopen(Request(self.base + path, data=data, headers=request_headers,
                               method=method), timeout=2)

    def base_body(self, **options):
        return {"model": "ergo-test", "messages": [{"role": "user", "content": "Hi"}],
                **options}

    def test_health_and_greedy_nonstream_usage(self):
        with urlopen(self.base + "/health", timeout=2) as response:
            health = json.load(response)
        self.assertEqual(health["kv_slots"], 1)
        self.assertEqual(health["model_family"], "ergo")
        self.assertEqual(health["context_window"], 16)
        self.assertEqual(health["max_output_tokens"], 32)
        self.assertEqual(health["capabilities"],
                         {"greedy_only": True, "sampling_supported": False})

        messages = [{"role": "user", "content": "Hi"}]
        with self.request("/v1/chat/completions", self.base_body(
                messages=messages, max_completion_tokens=3, reasoning_effort="high")) as response:
            result = json.load(response)
        self.assertEqual(self.engine.prepare_calls[-1], (messages, True, "high"))
        self.assertEqual(self.engine.calls[-1], ([11, 12], 3, 0))
        usage = result["usage"]
        self.assertEqual(usage["total_tokens"], 4)
        self.assertEqual(usage["context_window"], 16)
        self.assertEqual(usage["context_used_tokens"], 4)
        self.assertEqual(usage["prefill_boundary_ms"], 3.0)
        self.assertEqual(usage["prefill_timing_kind"], "prefill_boundary_not_kernel_only")
        self.assertEqual(usage["engine_total_ms"], 8.0)
        self.assertEqual(usage["decode_stream_ms"], 5.0)
        self.assertEqual(usage["tokens_per_second"], 400.0)
        for field in ("queue_wait_ms", "prompt_encoding_ms", "ttft_ms"):
            self.assertIsInstance(usage[field], (int, float))

    def test_nonstream_thinking_output_has_separate_reasoning_content(self):
        with self.request("/v1/chat/completions", self.base_body(
                max_completion_tokens=3, enable_thinking=True)) as response:
            result = json.load(response)
        message = result["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "thinking")
        self.assertEqual(message["content"], "Hi")

    def test_rejects_non_greedy_and_unsupported_options(self):
        for option in ({"temperature": 0.2}, {"top_p": 0.9}, {"top_k": 4},
                       {"min_p": 0.1}, {"seed": 3}, {"logprobs": True},
                       {"response_format": {"type": "json_object"}},
                       {"tools": [{"type": "function", "function": {"name": "x"}}]},
                       {"functions": [{"name": "x"}]}):
            with self.subTest(option=option):
                with self.assertRaises(HTTPError) as caught:
                    self.request("/v1/chat/completions",
                                 self.base_body(max_completion_tokens=3, **option))
                self.assertEqual(caught.exception.code, 400)
                error_body = json.loads(caught.exception.read())["error"]
                caught.exception.close()
                self.assertIn("unsupported", error_body["code"])
        self.assertEqual(self.engine.calls, [])

    def test_context_overflow_is_rejected_before_stream_headers(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/v1/chat/completions", self.base_body(
                messages=[{"role": "user", "content": "Explain this"}],
                stream=True, max_completion_tokens=15))
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(caught.exception.headers.get("Content-Type"), "application/json")
        caught.exception.close()
        self.assertEqual(self.engine.calls, [])

    def test_stream_usage_and_disconnect_cancellation_callback(self):
        with self.request("/v1/chat/completions", self.base_body(
                stream=True, max_completion_tokens=3,
                stream_options={"include_usage": True})) as response:
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                      if line.startswith("data: {")]
        usage = next(event["usage"] for event in reversed(events)
                     if event.get("usage") and event["usage"]["completion_tokens"] == 2)
        self.assertEqual(usage["context_window"], 16)
        self.assertEqual(usage["context_used_tokens"], 4)
        self.assertEqual(usage["prefill_timing_kind"], "prefill_boundary_not_kernel_only")
        self.assertEqual(len(self.engine.cancel_checks), 1)
        self.assertIs(self.engine.cancel_checks[0], False)
        self.assertIsNotNone(self.engine.cancel_callbacks[-1])

    def test_cookie_bound_generation_persists_progress_and_final_transcript(self):
        with self.request("/v1/sessions", {}) as response:
            created = json.load(response)
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        headers = {"Cookie": cookie}
        with self.request("/v1/chat/completions", self.base_body(
                stream=True, max_completion_tokens=3,
                stream_options={"include_usage": True}), headers=headers) as response:
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                      if line.startswith("data: {")]
        self.assertIsNotNone(self.engine.cancel_callbacks[-1])
        self.assertIs(self.engine.cancel_checks[0], False)
        progress = [event for event in events if event.get("choices") == []]
        self.assertGreaterEqual(len(progress), 2)
        self.assertEqual(progress[0]["usage"]["completion_tokens"], 0)
        self.assertEqual(progress[-2]["usage"]["completion_tokens"], 1)
        self.assertEqual(progress[-2]["usage"]["prefill_boundary_ms"], 3.0)
        final_usage = next(event["usage"] for event in reversed(events)
                           if event.get("usage") and event["usage"]["completion_tokens"] == 2)
        self.assertEqual(set(progress[-2]["usage"]), set(final_usage))
        self.assertEqual(progress[-2]["choices"], [])
        with self.request(f"/v1/sessions/{created['id']}", None,
                          headers={"Cookie": cookie}) as response:
            session = json.load(response)
        self.assertEqual(set(session["generation"]),
                         {"status", "metrics", "finish_reason", "updated_at"})
        self.assertEqual(session["generation"]["status"], "completed")
        self.assertEqual(session["generation"]["finish_reason"], "stop")
        self.assertEqual(session["generation"]["metrics"]["completion_tokens"], 2)
        self.assertEqual(session["messages"][-1]["role"], "assistant")
        self.assertEqual(session["messages"][-1]["content"], "Hi")

    def test_cookie_bound_reasoning_is_persisted_and_restored(self):
        with self.request("/v1/sessions", {}) as response:
            created = json.load(response)
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        headers = {"Cookie": cookie}
        with self.request("/v1/chat/completions", self.base_body(
                stream=True, enable_thinking=True, max_completion_tokens=3),
                headers=headers) as response:
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                      if line.startswith("data: {")]
        reasoning_events = [event for event in events
                            if event.get("choices", [{}])[0].get("delta", {}).get("reasoning_content")]
        self.assertEqual(len(reasoning_events), 1)
        with self.request(f"/v1/sessions/{created['id']}", None,
                          headers=headers) as response:
            session = json.load(response)
        self.assertEqual(session["generation"]["status"], "completed")
        self.assertEqual(session["messages"][-1]["reasoningContent"], "thinking")
        self.assertEqual(session["messages"][-1]["content"], "Hi")

    def test_cookie_bound_cancel_after_reload_stops_generation(self):
        self.engine.entered = threading.Event()
        self.engine.release = threading.Event()
        with self.request("/v1/sessions", {}) as response:
            created = json.load(response)
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]

        stream_body = []
        stream_done = threading.Event()

        def read_stream():
            with self.request("/v1/chat/completions", self.base_body(
                    stream=True, max_completion_tokens=3), headers={"Cookie": cookie}) as response:
                stream_body.append(response.read().decode())
            stream_done.set()

        client = threading.Thread(target=read_stream, daemon=True)
        client.start()
        self.assertTrue(self.engine.entered.wait(2))
        with self.request(f"/v1/sessions/{created['id']}/cancel", {},
                          headers={"Cookie": cookie}) as response:
            self.assertEqual(response.status, 202)
            self.assertEqual(json.load(response)["generation"]["status"], "cancelling")
        self.engine.release.set()
        client.join(2)
        self.assertTrue(stream_done.is_set())
        events = [json.loads(line[6:]) for line in stream_body[0].splitlines()
                  if line.startswith("data: {")]
        final = next(event for event in reversed(events)
                     if event.get("choices") and event["choices"][0].get("finish_reason"))
        self.assertEqual(final["choices"][0]["finish_reason"], "cancelled")
        self.assertTrue(self.engine.cancel_checks[-1])
        with self.request(f"/v1/sessions/{created['id']}", None,
                          headers={"Cookie": cookie}) as response:
            session = json.load(response)
        self.assertEqual(session["generation"]["status"], "cancelled")
        self.assertEqual(session["generation"]["finish_reason"], "cancelled")
        self.assertEqual(session["messages"][-1]["content"], "Hi")

    def test_cookie_bound_disconnect_does_not_cancel_but_legacy_stream_does(self):
        self.engine.entered = threading.Event()
        self.engine.release = threading.Event()
        with self.request("/v1/sessions", {}) as response:
            created = json.load(response)
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        open_response = threading.Event()
        response_holder = []

        def disconnected_client(headers):
            response = self.request("/v1/chat/completions", self.base_body(
                stream=True, max_completion_tokens=3), headers=headers)
            response_holder.append(response)
            open_response.set()

        client = threading.Thread(target=disconnected_client,
                                  args=({"Cookie": cookie},), daemon=True)
        client.start()
        self.assertTrue(open_response.wait(2))
        self.assertTrue(self.engine.entered.wait(2))
        with self.request(f"/v1/sessions/{created['id']}", None,
                          headers={"Cookie": cookie}) as response:
            partial = json.load(response)
        self.assertEqual(partial["generation"]["status"], "running")
        self.assertEqual(partial["generation"]["metrics"]["completion_tokens"], 1)
        self.assertEqual(partial["messages"][-1]["role"], "assistant")
        self.assertEqual(partial["messages"][-1]["content"], "Hi")
        response_holder[0].close()
        self.engine.release.set()
        client.join(2)
        self.assertIsNotNone(self.engine.cancel_callbacks[-1])
        self.assertEqual(self.engine.cancel_checks[-1], False)
        with self.request(f"/v1/sessions/{created['id']}", None,
                          headers={"Cookie": cookie}) as response:
            session = json.load(response)
        self.assertEqual(session["generation"]["status"], "completed")

        self.engine.entered = threading.Event()
        self.engine.release = threading.Event()
        with patch("openai_server.APIHandler.client_disconnected", return_value=True):
            unmatched_cookie = {"Cookie": "colibri_session=00000000-0000-4000-8000-000000000000"}
            legacy = threading.Thread(target=disconnected_client,
                                      args=(unmatched_cookie,), daemon=True)
            legacy.start()
            self.assertTrue(self.engine.entered.wait(2))
            response_holder[-1].close()
            self.engine.release.set()
            legacy.join(2)
        self.assertIsNotNone(self.engine.cancel_callbacks[-1])
        self.assertIs(self.engine.cancel_checks[-1], True)

    def test_completion_endpoint_is_rejected(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/v1/completions", {"model": "ergo-test", "prompt": "Hi"})
        self.assertEqual(caught.exception.code, 400)
        error_message = json.loads(caught.exception.read())["error"]["message"]
        caught.exception.close()
        self.assertIn("chat completions only", error_message)


class SchedulerHTTPTest(unittest.TestCase):
    def setUp(self):
        self.engine = BlockingEngine()
        self.server = APIServer(("127.0.0.1", 0), self.engine, "test-model",
                                max_tokens=16, max_queue=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"

    def tearDown(self):
        self.engine.release.set()
        self.server.scheduler.close()
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)

    def request(self):
        body = json.dumps({"model": "test-model", "messages": [
            {"role": "user", "content": "Hi"}]}).encode()
        return urlopen(Request(self.url, data=body, headers={"Content-Type": "application/json"}), timeout=2)

    def test_queue_full_returns_429_before_generation(self):
        first_errors = []

        def first_request():
            try:
                with self.request() as response: response.read()
            except Exception as error:
                first_errors.append(error)

        first = threading.Thread(target=first_request); first.start()
        self.assertTrue(self.engine.entered.wait(1))
        with self.assertRaises(HTTPError) as caught:
            self.request()
        error = json.loads(caught.exception.read())["error"]
        self.assertEqual(caught.exception.code, 429)
        self.assertEqual(caught.exception.headers["Retry-After"], "1")
        self.assertEqual(error["code"], "queue_full")
        self.engine.release.set(); first.join(2)
        self.assertEqual(first_errors, [])


if __name__ == "__main__":
    unittest.main()
