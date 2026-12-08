import os
import json
import orjson
from pathlib import Path
from importlib import resources
from typing import TYPE_CHECKING, Any, Iterable, Optional, Union

from h_adminsim.utils import log

if TYPE_CHECKING:
    from sconf import Config



def txt_load(path: str) -> str:
    """
    Load and return the content of a text file.

    Args:
        path (str): Path to the text file.

    Returns:
        str: The full content of the text file as a string.
    """
    with open(path, 'r') as f:
        content = f.read()
    return content    



def bundled_prompt(name: str) -> str:
    """
    Path of a prompt file shipped with H-AdminSim, e.g. for a policy's `Decision.negotiate(prompt_path)`.

    Args:
        name (str): The prompt's path under ``h_adminsim/assets/prompts`` (e.g.
                    ``negotiation/staff_fu_negotiation_policy_common_system.txt``), or just its file name (e.g.
                    ``staff_fu_negotiation_policy_common_system.txt``), looked up in the prompt folders, whose file names
                    are unique.

    Returns:
        str: The prompt's path (where it would be, for a name matching no single bundled prompt).
    """
    root = resources.files('h_adminsim.assets.prompts')
    path = root.joinpath(name)
    if not path.is_file() and '/' not in name:
        matches = [folder.joinpath(name) for folder in root.iterdir() if folder.is_dir() and folder.joinpath(name).is_file()]
        if len(matches) == 1:
            path = matches[0]
    return str(path)



def bundled_department_file() -> str:
    """
    Path of the department info file shipped with H-AdminSim (departments, specialties and tests hospitals draw).

    Returns:
        str: ``h_adminsim/assets/departments/department.json``.
    """
    return str(resources.files('h_adminsim.assets.departments').joinpath('department.json'))



def bundled_symptom_file() -> str:
    """
    Path of the symptom file shipped with H-AdminSim (each department's diseases and their symptoms).

    Returns:
        str: ``h_adminsim/assets/departments/symptom.json``.
    """
    return str(resources.files('h_adminsim.assets.departments').joinpath('symptom.json'))



def json_load(path: str) -> Any:
    """
    Load and parse a JSON file.

    Args:
        path (str): Path to the JSON file.

    Returns:
        Any: The parsed object (usually a dict or list).
    """
    with open(path, 'r') as f:
        return json.load(f)



def json_save(path: str, data: dict) -> None:
    """
    Save data as an indented JSON file.

    Args:
        path (str): Path to the json file.
        data (dict): Data to save.
    """
    with open(path, 'w') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)



def json_save_fast(path: str, data: dict, atomic: bool = False) -> None:
    """
    Save data as an indented JSON file using ``orjson`` (faster; infinities become null).

    Args:
        path (str): Path to the json file.
        data (dict): Data to save.
        atomic (bool, optional): Write the file next to the target (``<path>.tmp``) and then move it over the target,
                                 so that a reader or a crash never sees it half-written: for a file rewritten while
                                 others may read it, such as results saved during a run. Defaults to False.
    """
    content = orjson.dumps(data, option=orjson.OPT_INDENT_2)
    write_path = f'{path}.tmp' if atomic else path
    with open(write_path, 'wb') as f:
        f.write(content)
    if atomic:
        os.replace(write_path, path)



def yaml_save(file: str='data.yaml', data: Any = None) -> None:
    """
    Save a config object (anything with ``dumps()``, e.g. ``sconf.Config``) to a YAML file.

    Args:
        file (str, optional): Output file path. Defaults to 'data.yaml'.
        data (Any, optional): Config object to save. Defaults to None.
    """
    save_path = Path(file)
    log(data.dumps())
    with open(save_path, "w") as f:
        f.write(data.dumps(modified_color=None, quote_str=True))
        log(f"Config is saved at {save_path}")



def get_files(path: str, ext: Optional[str] = None) -> list[str]:
    """
    Recursively list the files under a directory, optionally filtered by filename suffix.

    Args:
        path (str): Directory to search.
        ext (Optional[str], optional): Filename suffix to keep; None keeps every file. Defaults to None.

    Returns:
        list[str]: Matching file paths.

    Raises:
        ValueError: If ``path`` is not a directory.
    """
    if not os.path.isdir(path):
        raise ValueError(f"Path {path} is not a directory.")
    
    files = []
    for root, _, filenames in os.walk(path):
        for filename in filenames:
            if ext is None or filename.endswith(ext):
                files.append(os.path.join(root, filename))
    
    return files



AGENT_DATA_SUFFIX = '_agent.json'



def agent_data_files(spec: Union[str, os.PathLike, Iterable]) -> list[str]:
    """
    The agent data files a path or a list of paths names: a file as it is, a folder's ``*_agent.json`` files at any
    depth (so a dataset's ``data/`` folder gives every hospital's ``agent_data/`` files), in order.

    Args:
        spec (Union[str, os.PathLike, Iterable]): A file or folder, or a list of them.

    Returns:
        list[str]: The files.

    Raises:
        FileNotFoundError: If a path does not exist.
    """
    files = []
    for entry in ([spec] if isinstance(spec, (str, os.PathLike)) else list(spec)):
        entry = os.fspath(entry)
        if os.path.isdir(entry):
            files += sorted(get_files(entry, ext=AGENT_DATA_SUFFIX))
        elif os.path.isfile(entry):
            files.append(entry)
        else:
            raise FileNotFoundError(f'No agent data at {entry}')
    return files



def result_agent_data(result_file: str, agent_data_path: Optional[str] = None) -> Optional[str]:
    """
    The agent data a result file (``<run>/<name>_agent_result.json``) was simulated on: ``<name>_agent.json`` in
    `agent_data_path`, else in the run's own copy (``<run>/agent_data``), else in its dataset's ``agent_data``
    folder (runs made before runs kept a copy).

    Args:
        result_file (str): The result file.
        agent_data_path (Optional[str], optional): Agent data folder to look in only. Defaults to None.

    Returns:
        Optional[str]: The file, or None if it is not found.
    """
    run_dir = os.path.dirname(os.path.abspath(result_file))
    name = f"{os.path.basename(result_file).split('_agent_result')[0]}{AGENT_DATA_SUFFIX}"
    folders = [agent_data_path] if agent_data_path else [os.path.join(run_dir, 'agent_data'), os.path.join(os.path.dirname(run_dir), 'agent_data')]
    return next((os.path.join(f, name) for f in folders if os.path.isfile(os.path.join(f, name))), None)



def make_project_dir(config: 'Config') -> Path:
    """
    Create ``<project>/<data_name>``; if it exists, a numbered name is used and written back to ``config.data_name``.

    Args:
        config (Config): Config with ``project`` and ``data_name``.

    Returns:
        Path: The created folder.
    """
    prefix = log('Make project folder')
    project = config.project
    name = config.data_name

    save_dir = os.path.join(project, name)
    if os.path.exists(save_dir):
        log(f'{prefix}: Project {save_dir} already exists. New folder will be created.')
        name = name + str(len(os.listdir(project))+1)
        config.data_name = name
        save_dir = os.path.join(project, name)
    
    os.makedirs(project, exist_ok=True)
    os.makedirs(save_dir)
    
    return Path(save_dir)
