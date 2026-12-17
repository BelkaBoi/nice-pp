"""开发调试入口。"""

from src.bootstrap import start_gui


def main() -> None:
    """启动启用详细日志的界面。"""
    start_gui(debug=True)


if __name__ == "__main__":
    main()
