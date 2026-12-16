#!/usr/bin/env python3
"""RoboKeeperSim 앱 (Godot 화면 + 파이썬 백엔드). 시작 화면에서 개발 / 시험 / 회귀 모드를 고른다.

  python3 tools/app.py                       # 시작 화면
  python3 tools/app.py --mode dev            # 바로 개발 모드 (지난 조건)
  python3 tools/app.py --mode test --scenario scenarios/R01_random_ideal.yaml
  python3 tools/app.py --train-continuous    # 연속 지령 학습 시작 / 이어서 학습
  python3 tools/app.py --eval-continuous     # 연속 지령 고정 모델 평가
  python3 tools/app.py --no-ros              # ROS 발행 끔
옵션: --window 1500x900, --shot 경로 --shot-delay 초 (화면 저장 뒤 종료), --selftest 폴더 (UI 자체 시험), --view N
ROS 를 쓰려면 먼저 source /opt/ros/humble/setup.bash && source ../Robokeeper_ws/install/setup.bash
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--train-continuous', '--train-early', '--train-p2', dest='train_p2', action='store_true')
    modes.add_argument('--eval-continuous', '--eval-early', '--eval-p2', dest='eval_p2', action='store_true')
    modes.add_argument('--mode', choices=['dev', 'test', 'regress'], default=None)
    ap.add_argument('--scenario', default=None)
    ap.add_argument('--no-ros', action='store_true')
    ap.add_argument('--window', default='1500x900')
    ap.add_argument('--shot', default=None)
    ap.add_argument('--shot-delay', default=None)
    ap.add_argument('--shot-tab', default=None)
    ap.add_argument('--shot-help', action='store_true')
    ap.add_argument('--view', default=None)
    ap.add_argument('--selftest', default=None)
    ap.add_argument('--max-fps', default=None)
    a = vars(ap.parse_args())
    from rk_sim.server import Backend
    Backend(a).run()


if __name__ == '__main__':
    main()
