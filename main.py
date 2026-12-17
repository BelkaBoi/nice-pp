"""用户桌面入口。"""

from src.bootstrap import start_gui


def main() -> None:
    """启动正式界面。"""
    start_gui(debug=False)


if __name__ == "__main__":
    main()
