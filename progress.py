"""Small terminal spinner for long-running startup work."""
import shutil
import sys
import threading


class Spinner:
    FRAMES = '/|\\-'

    def __init__(self, message, done_message=None, stream=None):
        self.message = message
        self.done_message = done_message or message
        self.stream = stream or sys.stdout
        self.enabled = self.stream.isatty()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def __enter__(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._animate, daemon=True)
            self._thread.start()
        else:
            self.stream.write(f'[*] {self.message}...\n')
            self.stream.flush()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()

        if exc_type is None:
            self.stream.write(f'\r\x1b[2K[OK] {self.done_message}\n'
                              if self.enabled else f'[OK] {self.done_message}\n')
        else:
            self.stream.write(f'\r\x1b[2K[ERR] {self.message}\n'
                              if self.enabled else f'[ERR] {self.message}\n')
        self.stream.flush()

    def update(self, message):
        with self._lock:
            self.message = message

    def _animate(self):
        index = 0
        while not self._stop.wait(0.1):
            with self._lock:
                message = self.message
            width = max(1, shutil.get_terminal_size((80, 20)).columns - 3)
            line = f'{self.FRAMES[index % len(self.FRAMES)]} {message}'
            self.stream.write(f'\r\x1b[2K{line[:width]}')
            self.stream.flush()
            index += 1
