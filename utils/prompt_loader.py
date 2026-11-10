"""提示词加载：内容放 prompts/*.txt，路径在 config/prompts.yml 里配置。"""

from utils.config_handler import prompts_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def _read_prompt(config_key: str) -> str:
    relative_path = prompts_conf.get(config_key)
    if not relative_path:
        raise KeyError(f"config/prompts.yml 缺少配置项：{config_key}")
    path = get_abs_path(relative_path)
    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()
    except OSError as exc:
        logger.error("[提示词]读取失败 %s: %s", path, exc)
        raise


def load_system_prompts() -> str:
    return _read_prompt("main_prompt_path")


def load_quiz_prompts() -> str:
    return _read_prompt("quiz_prompt_path")
