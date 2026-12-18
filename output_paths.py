"""默认输出始终位于项目的 output 目录，无需从固定工作目录启动。"""
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent/'output'


def mode_folder(mode):
    # 并行结果保留原路径，其余调度写入独立子目录。
    return '' if mode == 'parallel' else mode


def output_file(path,folder):
    # 旧命令中的单独文件名自动按类型归档，显式指定其他路径时保留该路径。
    if path.parent == Path('.'):
        path = OUTPUT/folder/path
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def input_csv(path):
    if path.parent == Path('.') and not path.exists():
        return OUTPUT/'csv'/path
    return path
