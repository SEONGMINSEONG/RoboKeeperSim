#!/usr/bin/env python3
"""(호환용) 예전 뷰어 진입점 → 새 앱(tools/app.py)의 개발 모드로 넘긴다.

  python3 tools/run_viewer.py            # = tools/app.py --mode dev
  python3 tools/run_viewer.py --ros      # ROS 발행은 앱의 ROS 탭(ros.enabled)에서 켠다. 이 플래그는 켠 상태로 시작
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a not in ('--ros',)]
    cmd = [sys.executable, os.path.join(ROOT, 'tools', 'app.py'), '--mode', 'dev', *args]
    if '--ros' not in sys.argv:
        cmd.append('--no-ros')
    print('run_viewer.py 는 tools/app.py 로 통합됨 →', ' '.join(cmd[1:]), flush=True)
    sys.exit(subprocess.call(cmd))
