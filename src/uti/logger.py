"""
create a logging object to save command line outputs to a logfile
"""

import logging

def setup_logger(level=logging.INFO, path="../log/logfile.log"):
    # add a separator after each restart of program
    with open(path, "a", encoding="utf-8") as f:
        f.write("---\n")

    logger = logging.getLogger()          # root logger
    logger.setLevel(level)
    logger.handlers.clear()               # avoid duplicate handlers

    # format with timestamps, names, message
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in (logging.FileHandler(path, mode="a", encoding="utf-8"), logging.StreamHandler()):   # print in file + console
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger