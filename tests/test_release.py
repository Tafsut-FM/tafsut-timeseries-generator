"""Check the installed CLI and the online publication protocol."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from tafsut_generator.buffer import acknowledge, ready_batches


def example_sampler(config, rng):
    series = rng.normal(size=config.total_length)
    series[0] = np.nan
    return series


class ReleaseTests(unittest.TestCase):
    def test_default_is_independent_of_worker_count_and_chunk_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_cli("--output-dir", root / "serial")
            self.run_cli("--output-dir", root / "parallel", "--workers", 2, "--chunk-size", 7)
            manifest, = ready_batches(root / "serial")
            path = root / "serial" / manifest["path"]
            values = np.load(path, allow_pickle=False)

            self.assertEqual(values.shape, (256, 1216))
            self.assertEqual(values.dtype, np.dtype("float32"))
            self.assertEqual(manifest["shape"], list(values.shape))
            self.assertEqual(manifest["bytes"], path.stat().st_size)
            components = manifest["component_summary"]
            self.assertEqual(len(components), 24)
            self.assertTrue(all(component["rows"] > 0 for component in components))
            self.assertEqual(sum(component["rows"] for component in components), len(values))
            self.assertTrue(np.isfinite(values).any(axis=1).all())
            self.assertFalse((np.isnan(values) | np.isneginf(values)).any())
            self.assertEqual(manifest["seed"], 42)
            parallel = root / "parallel" / manifest["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             hashlib.sha256(parallel.read_bytes()).hexdigest())

    def test_backpressure_acknowledgement_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preset = root / "custom.json"
            preset.write_text(json.dumps({
                "version": 1,
                "name": "test-sampler",
                "components": [{
                    "name": "noise", "weight": 1, "sampler": "test_release:example_sampler",
                }],
            }), encoding="utf-8")
            buffer = root / "buffer"
            args = [
                "--output-dir", buffer, "--config", preset, "--rows", 4,
                "--context", 8, "--horizon", 2, "--workers", 2, "--chunk-size", 1,
                "--poll-seconds", 0.05,
            ]
            command, env = self.command(*args, "--batches", 0)
            log = root / "producer.log"
            with log.open("w", encoding="utf-8") as output:
                producer = subprocess.Popen(command, env=env, stdout=output, stderr=output)
                try:
                    self.wait_for_full(buffer, producer, [0, 1])
                    other = self.run_cli(*args, check=False)
                    self.assertNotEqual(other.returncode, 0)
                    self.assertIn("Could not lock", other.stderr)

                    acknowledge(buffer, 1)
                    self.wait_for_full(buffer, producer, [1, 2])
                    self.assertFalse((buffer / "data" / "batch_000000.npy").exists())
                    newest = np.load(buffer / "data" / "batch_000002.npy", allow_pickle=False)
                    self.assertTrue(np.isposinf(newest[:, 0]).all())
                    self.assertTrue(np.isfinite(newest[:, 1:]).all())

                    stop = buffer / "STOP"
                    stop.touch()
                    self.assertEqual(producer.wait(timeout=30), 0)
                    state = json.loads((buffer / "buffer_state.json").read_text(encoding="utf-8"))
                    self.assertEqual(state["status"], "stopped")
                    stop.unlink()
                    self.run_cli(*args, "--batches", 3)
                    self.assertEqual([m["generation_id"] for m in ready_batches(buffer)], [1, 2])
                except Exception as exc:
                    output.flush()
                    exc.add_note(log.read_text(encoding="utf-8"))
                    raise
                finally:
                    if producer.poll() is None:
                        producer.terminate()
                        producer.wait(timeout=30)

    def wait_for_full(self, root, producer, expected_generations):
        deadline = time.monotonic() + 45
        state_path = root / "buffer_state.json"
        while producer.poll() is None and time.monotonic() < deadline:
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if (state["status"] == "buffer_full"
                        and [m["generation_id"] for m in ready_batches(root)]
                        == expected_generations):
                    return
            time.sleep(0.05)
        self.fail(f"Producer did not reach a full buffer with {expected_generations}")

    @staticmethod
    def command(*args):
        env = os.environ | {"PYTHONPATH": str(Path(__file__).resolve().parent)}
        command = [sys.executable, "-m", "tafsut_generator", *map(str, args)]
        return command, env

    def run_cli(self, *args, check=True):
        command, env = self.command(*args)
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
        if check and result.returncode:
            self.fail(result.stdout + result.stderr)
        return result
