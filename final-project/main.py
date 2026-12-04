"""在 PyCharm 直接运行默认检查；random 命令用于随机按键检查。"""

import argparse
import json

from check_environment import check_environment
from random_actions import run_random


def main():
    parser = argparse.ArgumentParser(description="小组独立游戏接口：check / random")
    parser.add_argument("command", nargs="?", choices=["setup", "check", "random"], default="check")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--run-name", default="random_demo")
    parser.add_argument("--state-dim", type=int, choices=[68, 80], default=68)
    args = parser.parse_args()

    if args.command in ("setup", "check"):
        print(json.dumps(check_environment(args.state_dim), ensure_ascii=False, indent=2))
        print("环境检查通过，可以开始操作游戏接口。")
    else:
        target = run_random(args.episodes, args.seed, args.max_steps, args.run_name, args.state_dim)
        print("记录已保存：", target)


if __name__ == "__main__":
    main()
