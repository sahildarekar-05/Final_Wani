import json
import os

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'config.json',
)


def _load_config() -> dict:
    """Load and return the parsed JSON config from src/config.json."""
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(f'Something went wrong loading your config file ({CONFIG_PATH}): {e}') from e


def get_classes():
    config = _load_config()
    classes = config['classes']
    assert len(classes) > 0, 'You need to specify classes inside of config.json e.g. {"classes":["hello", "iloveyou", "hola"]}'
    return classes


def get_colors():
    config = _load_config()
    classes = config['classes']
    colors = config['colors']
    assert len(colors) > 0, 'You need to specify colors in RGB inside of config.json e.g. {"colors":[[131, 193, 103], [240, 172, 95]]}'
    assert len(classes) == len(colors), f'Please specify one color per class. You have {len(colors)} colours and {len(classes)} classes'
    return colors


if __name__ == '__main__':
    classes = get_classes()
    print(classes)