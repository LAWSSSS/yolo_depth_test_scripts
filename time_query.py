"""简单时间查询脚本。

用法:
    python time_query.py
    python time_query.py --utc
    python time_query.py --format timestamp
    python time_query.py --format all
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone


def get_current_time(use_utc: bool) -> datetime:
    """返回当前时间。"""
    if use_utc:
        return datetime.now(timezone.utc)
    return datetime.now().astimezone()


def format_output(current_time: datetime, output_format: str) -> str:
    """按指定格式生成输出内容。"""
    if output_format == "timestamp":
        return str(int(current_time.timestamp()))
    if output_format == "iso":
        return current_time.isoformat()
    return "\n".join(
        [
            f"timezone: {current_time.tzname()}",
            f"iso: {current_time.isoformat()}",
            f"timestamp: {int(current_time.timestamp())}",
        ]
    )


def main() -> None:
    """解析参数并打印当前时间。"""
    parser = argparse.ArgumentParser(description="查询当前时间")
    parser.add_argument(
        "--utc",
        action="store_true",
        help="输出 UTC 时间，默认输出本地时间",
    )
    parser.add_argument(
        "--format",
        choices=("all", "iso", "timestamp"),
        default="all",
        help="输出格式: all / iso / timestamp",
    )
    args = parser.parse_args()

    current_time = get_current_time(use_utc=args.utc)
    print(format_output(current_time=current_time, output_format=args.format))


if __name__ == "__main__":
    main()
