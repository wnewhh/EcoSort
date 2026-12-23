"""兼容原来的脚本路径。评估实现统一存放在 tests/assessment。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from assessment.check_guarded import *  # 保留原有导入接口

if __name__ == "__main__":
    main()
