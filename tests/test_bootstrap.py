"""받아쓴 원문·요약은 로컬에만: 데이터 폴더가 git 저장소 안이면 시작하지 않는다."""
import pytest

from sorimal.bootstrap import DataHomeError, build_container, ensure_local_only, git_work_tree


def test_저장소_밖_폴더는_통과(tmp_path):
    assert git_work_tree(tmp_path / "home") is None
    ensure_local_only(tmp_path / "home")


def test_저장소_안_폴더는_거부(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    home = tmp_path / "repo" / "data" / "sorimal"
    assert git_work_tree(home) == (tmp_path / "repo").resolve()
    with pytest.raises(DataHomeError, match="git 저장소"):
        build_container(home=home)
    assert not home.exists()  # 폴더도 만들지 않는다


def test_git_worktree_파일도_저장소로_본다(tmp_path):
    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / ".git").write_text("gitdir: ../main/.git/worktrees/wt", encoding="utf-8")
    with pytest.raises(DataHomeError):
        ensure_local_only(tmp_path / "wt" / "home")
