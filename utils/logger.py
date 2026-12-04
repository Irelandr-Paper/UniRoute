import os
import time


class Logger:
    def __init__(self, log_file=None, level="info"):
        self.log_file = log_file
        self.levels = {"debug": 10, "info": 20, "warn": 30, "error": 40}
        self.level = self.levels.get(level.lower(), 20)

        if log_file is not None:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            # Clear the file during initialization.
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("")

    def _log(self, level_name, *msg):
        if self.levels[level_name] < self.level:
            return
        t = time.strftime("%Y-%m-%d %H:%M:%S")
        text = " ".join(map(str, msg))
        line = f"[{t}] [{level_name.upper()}] {text}"

        print(line)
        if self.log_file is not None:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def __call__(self, *msg):
        # Default calls omit the [INFO] tag.
        if self.levels["info"] < self.level:
            return
        t = time.strftime("%Y-%m-%d %H:%M:%S")
        text = " ".join(map(str, msg))
        line = f"[{t}] {text}"  # Omit [INFO].
        print(line)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def debug(self, *msg):
        self._log("debug", *msg)

    def info(self, *msg):
        self._log("info", *msg)

    def warn(self, *msg):
        self._log("warn", *msg)

    def error(self, *msg):
        self._log("error", *msg)
