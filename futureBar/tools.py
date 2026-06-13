#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/06/13 10:29:15

import os
from typing import List, Any
from concurrent.futures import Future
from tqdm.std import tqdm as std_tqdm

cpu_count = os.cpu_count()
CPU_KERNEL_NUM = 8 if cpu_count is None else cpu_count


def colorstr(*args):
    r"""Copy from https://github.com/ultralytics
    Colors a string based on the provided color and style arguments. Utilizes ANSI escape codes.
    See https://en.wikipedia.org/wiki/ANSI_escape_code for more details.
    This function can be called in two ways:
        - colorstr('color', 'style', 'your string')
        - colorstr('your string')
    In the second form, 'blue' and 'bold' will be applied by default.
    Args:
        *args (str | Path): A sequence of strings where the first n-1 strings are color and style arguments,
                      and the last string is the one to be colored.
    Supported Colors and Styles:
        Basic Colors: 'black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white'
        Bright Colors: 'bright_black', 'bright_red', 'bright_green', 'bright_yellow',
                       'bright_blue', 'bright_magenta', 'bright_cyan', 'bright_white'
        Misc: 'end', 'bold', 'underline'
    Returns:
        (str): The args string wrapped with ANSI escape codes for the specified color and style.
    Examples:
        >>> colorstr("blue", "bold", "hello world")
        >>> "\033[34m\033[1mhello world\033[0m"
    """

    assert len(args) > 0, "colorstr() takes at least one argument (the string to color)"
    *args, string = args if len(args) > 1 else ("blue", "bold", args[0])  # color arguments, string
    colors = {
        "black": "\033[30m",  # basic colors
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "white": "\033[37m",
        "bright_black": "\033[90m",  # bright colors
        "bright_red": "\033[91m",
        "bright_green": "\033[92m",
        "bright_yellow": "\033[93m",
        "bright_blue": "\033[94m",
        "bright_magenta": "\033[95m",
        "bright_cyan": "\033[96m",
        "bright_white": "\033[97m",
        "end": "\033[0m",  # misc
        "bold": "\033[1m",
        "underline": "\033[4m",
    }
    return "".join(colors[x] for x in args) + f"{string}" + colors["end"]


class TqdmFutureCallback(object):
    """多线程、多进程任务进度条回调

    :param int timeout: future 超时时间, 默认20秒
    """

    def __init__(self, timeout: int = 20):
        self.future_error = list()
        self.timeout = timeout
    
    def __call__(
            self, future: Future, bar: std_tqdm, param_args, param_kwargs, 
            results: List[Any], index: int, *args, **kwargs
        ):
        try:
            result = future.result(timeout=self.timeout)
            results[index] = result
        except Exception as e:
            self.future_error.append((param_args, param_kwargs, e, index))
        finally:
            bar.update(1)
