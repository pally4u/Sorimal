"""`sorimal` 또는 `python -m sorimal` 로 로컬 웹 서버를 띄운다."""
from __future__ import annotations

import argparse
import logging
import sys
import webbrowser

from . import __version__


def safe_console() -> None:
    """한국어 Windows 에서 출력이 파일·파이프로 갈 때(cp949) 인코딩할 수 없는 문자로 죽지 않게 한다."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> None:
    safe_console()
    parser = argparse.ArgumentParser(prog="sorimal", description="Sorimal — 받아쓰기·요약 로컬 웹 도구")
    parser.add_argument("--host", default="127.0.0.1", help="바인딩 주소 (기본 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="브라우저를 자동으로 연다")
    parser.add_argument("--home", help="설정·결과를 둘 폴더 (기본 ~/.sorimal, 환경 변수 SORIMAL_HOME)")
    parser.add_argument("--version", action="version", version=f"sorimal {__version__}")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.home:
        import os

        os.environ["SORIMAL_HOME"] = args.home
    import uvicorn

    from .bootstrap import DataHomeError, build_container, data_home
    from .presentation.api import create_app

    extra_hosts = None
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "⚠️  127.0.0.1 이 아닌 주소로 띄웁니다. 같은 네트워크의 다른 기기가 설정 화면(API 키 등록)과 "
            "작업 결과에 접근할 수 있습니다."
        )
        extra_hosts = {args.host}
    try:
        container = build_container(extra_hosts=extra_hosts)
    except DataHomeError as exc:
        raise SystemExit(f"시작하지 않음: {exc}") from None
    app = create_app(container)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"Sorimal {__version__} - {url}  (데이터 폴더: {data_home()})")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
