"""Original fixed-window reader isolation, with explicit partial coverage."""

import multiprocessing as mp
import pickle
import signal
from pathlib import Path

import torch


class ValidationReadError(RuntimeError):
    """A fixed-window failure containing only safe diagnostics."""


class ValidationImageError(OSError):
    """A skippable image error containing only safe diagnostics."""


def error_summary(error):
    if isinstance(error, (ValidationReadError, ValidationImageError)):
        return str(error)
    parts = []
    while error is not None:
        trace = error.__traceback__
        while trace is not None and trace.tb_next is not None:
            trace = trace.tb_next
        location = (
            f"{Path(trace.tb_frame.f_code.co_filename).name}:{trace.tb_lineno}"
            if trace
            else "unknown"
        )
        parts.append(f"{type(error).__name__}@{location}")
        error = error.__cause__ or (
            None if error.__suppress_context__ else error.__context__
        )
    return " <- ".join(parts)


def read_windows(dataset, connection):
    torch.set_num_threads(1)
    try:
        while (index := connection.recv()) is not None:
            try:
                response = ("sample", dataset[index])
            except OSError as error:
                response = ("skip", error_summary(error))
            except Exception as error:
                response = ("error", error_summary(error))
            # CPU tensor bytes do not depend on the lifetime of this worker.
            connection.send_bytes(pickle.dumps(response, protocol=5))
    finally:
        connection.close()


class IsolatedValidationLoader:
    """One known manifest ID per request; only image errors/SIGSEGV are skippable."""

    def __init__(self, dataset, indices, batch_size, collate, timeout=600):
        self.dataset, self.indices = dataset, indices
        self.batch_size, self.collate, self.timeout = batch_size, collate, timeout
        self.worker = self.connection = None
        self.skipped = []

    def start(self):
        context = mp.get_context("forkserver")
        self.connection, child = context.Pipe()
        self.worker = context.Process(
            target=read_windows, args=(self.dataset, child), daemon=True
        )
        self.worker.start()
        child.close()

    def close(self):
        if self.worker is not None:
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join()
            self.connection.close()
            self.worker = self.connection = None

    def __iter__(self):
        self.skipped = []
        samples = []
        try:
            for index in self.indices:
                if self.worker is None:
                    self.start()
                record = self.dataset.records[index]
                self.connection.send(index)
                try:
                    if not self.connection.poll(self.timeout):
                        raise TimeoutError(f"Validation timed out at {record['id']}")
                    status, value = pickle.loads(self.connection.recv_bytes())
                except EOFError:
                    self.worker.join()
                    exitcode = self.worker.exitcode
                    self.close()
                    if exitcode != -signal.SIGSEGV:
                        raise RuntimeError(
                            f"Validation reader exited with code {exitcode}"
                        ) from None
                    status, value = "skip", "SIGSEGV"
                if status == "skip":
                    self.skipped.append(
                        {
                            "source": self.dataset.source_name,
                            "id": record["id"],
                            "reason": value,
                        }
                    )
                elif status == "error":
                    raise RuntimeError(
                        f"Fixed validation source={self.dataset.source_name} id={record['id']}: {value}"
                    )
                else:
                    samples.append(value)
                    if len(samples) == self.batch_size:
                        yield self.collate(samples)
                        samples = []
            if samples:
                yield self.collate(samples)
        finally:
            self.close()
