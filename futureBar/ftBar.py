#!/usr/bin/env python3
# encoding: utf-8
# @author: firstelfin
# @time: 2026/06/13 10:39:47

from tqdm import tqdm
from loguru import logger
from copy import deepcopy
from typing import Any, List
from functools import partial
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from .tools import TqdmFutureCallback, colorstr, CPU_KERNEL_NUM


class FutureBar(object):
    """多进程、多线程并发执行任务, 并显示进度条. 进度条统一管理类, 异步对象错误收集重试自动化.

    :param bool use_process: 是否使用多进程, 默认为False, 即使用多线程
    :param int timeout: 异步任务超时时间, 默认为20秒
    :param int max_workers: 最大并发数, 默认为None, 自动根据CPU核数设置
    :param func initializer: future初始化函数, 默认为None
    :param tuple initargs: future初始化参数, 默认为()
    :param mp_context: multiprocessing context, 默认为None

    其他参数全部是tqdm的参数.
    """

    def __init__(
            self, use_process=False, timeout=20, max_workers=None,
            initializer=None, initargs=(), mp_context=None,
            iterable=None, total=None, desc=None, colour="#CD8500",
            leave=True, file=None, ncols=None, mininterval=0.1, 
            maxinterval=10.0, miniters=None, ascii=None, disable=False, 
            unit='it', unit_scale=False, dynamic_ncols=False, smoothing=0.3, 
            bar_format=None, initial=0, position=None, postfix=None, 
            unit_divisor=1000, write_bytes=False, lock_args=None, nrows=None, 
            delay=0, gui=False, **kwargs
        ):
        self.initializer = initializer
        self.initargs = initargs
        self.mp_context = mp_context
        self.max_workers = max_workers if isinstance(max_workers, int) else max(CPU_KERNEL_NUM // 2, 6)
        self.use_process = use_process
        self.bar_callback = TqdmFutureCallback(timeout=timeout)
        new_desc = colorstr("bright_blue", "bold", desc) if isinstance(desc, str) else desc
        self.bar_kwargs = {
            "iterable": iterable, "total": total, "desc": new_desc, "colour": colour,
            "leave": leave, "file": file, "ncols": ncols, "mininterval": mininterval,
            "maxinterval": maxinterval, "miniters": miniters, "ascii": ascii, "disable": disable,
            "unit": unit, "unit_scale": unit_scale, "dynamic_ncols": dynamic_ncols, "smoothing": smoothing,
            "bar_format": bar_format, "initial": initial, "position": position, "postfix": postfix,
            "unit_divisor": unit_divisor, "write_bytes": write_bytes, "lock_args": lock_args, "nrows": nrows,
            "delay": delay, "gui": gui,
        }
        self.bar_kwargs.update(kwargs)
    
    def init_bar(self):
        self.bar = tqdm(**self.bar_kwargs)
        return self.bar

    def get_concurrent_executor(self):
        if self.use_process:
            return ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=self.mp_context,
                initializer=self.initializer,
                initargs=self.initargs,
            )
        else:
            return ThreadPoolExecutor(
                max_workers=self.max_workers,
                initializer=self.initializer,
                initargs=self.initargs,
            )
    
    def retry_failed_tasks(self, exec_func, results):
        """重新尝试执行报错的任务.

        Args:
            exec_func (callable): 报错的执行任务偏函数
            results (List[Any]): 执行结果列表

        Returns:
            List[Any]: 无返回, 使用results列表保存执行结果
        """
        if self.bar_callback.future_error:
            logger.warning(f"There are {len(self.bar_callback.future_error)} errors in the concurrent tasks.")
        else:
            return None
        
        logger.info(f"Retrying {len(self.bar_callback.future_error)} tasks...")
        for param_args, param_kwargs, e, idx in self.bar_callback.future_error:
            result = exec_func(*param_args, **param_kwargs)
            results[idx] = result

    def __call__(self, exec_func, params, *args, **kwargs):
        """自定义多进程、多线程执行接口

        :param callable exec_func: 执行函数
        :param iterable params: 参数列表[可迭代对象], 每个元素包含一个参数元组(args, kwargs)
        """

        # 初始化进度条对象
        total = len(list(deepcopy(params))) if "total" not in kwargs else kwargs["total"]
        self.bar_kwargs.update({"total": total})
        self.bar = self.init_bar()
        results: List[Any] = [None] * total

        # 调度多现场、多进程执行任务
        with self.get_concurrent_executor() as executor:  # TODO: 多进程执行是有问题的, 循环直接退出没有等待执行
            for idx, (param_args, param_kwargs) in enumerate(params):
                future = executor.submit(exec_func, *param_args, **param_kwargs)
                callback = partial(
                    self.bar_callback, bar=self.bar,
                    param_args=param_args, param_kwargs=param_kwargs,
                    results = results, index=idx)
                future.add_done_callback(callback)

        # 释放进度条, 并重试错误任务
        self.bar.close()
        self.retry_failed_tasks(exec_func=exec_func, results=results)
        return results
