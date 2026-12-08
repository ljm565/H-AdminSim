import os
import random
import numpy as np
from sconf import Config
from pathlib import Path
from importlib import resources
from typing import Optional, Union

from h_adminsim.task.fhir_manager import FHIRManager
from h_adminsim.tools.data_converter import DataConverter
from h_adminsim.tools.agent_data_builder import AgentDataBuilder
from h_adminsim.tools.synthdat.cohort_synthesizer import CohortSynthesizer
from h_adminsim.tools.synthdat.hospital_synthesizer import HospitalSynthesizer
from h_adminsim.tools.custom_data import check_department_info, check_symptom_map, load_symptom_map
from h_adminsim.utils import Information, colorstr, log
from h_adminsim.utils.random_utils import random_uuid
from h_adminsim.utils.filesys_utils import get_files, json_load, yaml_save



class DataGenerator:
    def __init__(self,
                 task: Union[str, list[str]] = ['first_visit'],
                 care_level: str = 'primary',
                 config: Optional[Union[str, Config]] = None):
        """
        Initialize the data generator.
        If `config` is provided, `care_level` is ignored and the config is used as-is.
        Otherwise, a built-in config is loaded based on `care_level`.

        Args:
            task (Union[str, list[str]], optional): Task(s) to synthesize. Defaults to ['first_visit'].
            care_level (str, optional): Care level preset used when `config` is None. One of 'primary', 'secondary', 'tertiary'. Defaults to 'primary'.
            config (Optional[Union[str, Config]], optional): A file path or Config instance. Defaults to None.

        Raises:
            ValueError: If `care_level` is invalid.
            TypeError: If `task` is not a str, list, or tuple.
        """

        # Initialize variable conditions
        ## Configuration type
        if config is not None:
            if care_level != 'primary':     # Non-default care_level is silently overridden by config
                log(f'care_level={care_level} is ignored because config is provided.', level='warning')
            self._care_level = None
        else:
            valid_levels = ('primary', 'secondary', 'tertiary')
            if care_level not in valid_levels:
                raise ValueError(colorstr("red", f"Invalid care_level: '{care_level}'. Expected one of: {valid_levels}."))
            self._care_level = care_level

        ## Task type
        if isinstance(task, str):
            task = [task]
        elif not isinstance(task, list):
            raise TypeError(colorstr("red", f'Invalid task type: {type(task).__name__}'))    

        # Initialize necessary information
        self.config = self.load_config(config)
        self.task = self._task_builder(task)
        self._env_setup(self.config)
        self.fhir_url = self.config.get('fhir_url', None)
        self._save_dir = None


    @property
    def save_dir(self) -> Optional[Path]:
        """
        The dataset folder `build` wrote to: ``args.yaml``, ``data/<hospital>/`` (the hospital file, ``cohort/``,
        ``agent_data/``) and optionally ``fhir_data/``.

        Returns:
            Optional[Path]: The folder, or None before `build`.
        """
        return self._save_dir


    def load_config(self, config: Optional[Union[str, Config]] = None) -> Config:
        """
        Load a configuration object: the built-in `self._care_level` preset for None, a file for a str, or a Config
        as-is.

        Args:
            config (Optional[Union[str, Config]], optional): A file path or Config instance. Defaults to None.

        Raises:
            TypeError: If `config` is not None, str, or Config.

        Returns:
            Config: A fully initialized Config object.
        """
        # Case 1: config is None -> load built-in config based on care_level
        if config is None:
            log(f"No config provided; using default {self._care_level} config.", "warning")
            default_path = str(resources.files("h_adminsim.assets.configs").joinpath(f"data4{self._care_level}.yaml"))
            return Config(default_path)

        # Case 2: config is a string path
        if isinstance(config, str):
            config_inst = Config(config)
            return config_inst

        # Case 3: config is already a Config object
        if isinstance(config, Config):
            return config

        # Otherwise error
        raise TypeError(
            colorstr("red", f"Invalid config: expected None, str, or Config, got {type(config).__name__}")
        )
    

    def _task_builder(self, task: list[str]) -> Information:
        """
        Set up the requested tasks and the cohort synthesizer.
        `follow_up_visit` cannot run standalone, so `first_visit` is added automatically when missing.

        Args:
            task (list[str]): Task list for synthesizing data. Valid values: 'first_visit', 'follow_up_visit'.

        Raises:
            ValueError: If `task` is empty or contains unknown values.

        Returns:
            Information: The requested `tasks` set, `with_follow_up`, and the `cohort_synthesizer` (the hospital
                         synthesizer, which creates the dataset folder, is made by `build`).
        """
        task, valid_tasks = list(task), {'first_visit', 'follow_up_visit'}
        unknown = set(task) - valid_tasks

        # Check task validity
        if not task or unknown:
            raise ValueError(colorstr("red", f"Invalid task(s): {unknown}. Expected {valid_tasks}."))
        
        # `follow_up_visit` cannot run standalone; it requires first_visit data
        if 'follow_up_visit' in task and 'first_visit' not in task:
            log("'follow_up_visit' task requires 'first_visit' task. Adding 'first_visit' to task set.", level="warning")
            task.append('first_visit')

        # Initialize task
        with_follow_up = 'follow_up_visit' in task
        return Information(
            tasks=set(task),
            with_follow_up=with_follow_up,
            cohort_synthesizer=CohortSynthesizer(self.config, with_follow_up=with_follow_up),
        )


    def _env_setup(self, config: Config) -> None:
        """
        Initialize environment-level random seeds using the given configuration.

        Args:
            config (Config): Configuration containing the seed value.
        """
        random.seed(config.seed)
        np.random.seed(config.seed)
    

    def build(self,
              sanity_check: bool = True,
              convert_to_fhir: bool = False,
              build_agent_data: bool = True,
              department_info_path: Optional[str] = None,
              symptom_file_path: Optional[str] = None,
              dataset_dir: Optional[str] = None,
              cohort: bool = True) -> Information:
        """
        Build the data: a new dataset's hospitals, or the hospitals of `dataset_dir`; then a patient cohort for each
        (``data/<hospital>/cohort/<name>.json``), the optional FHIR conversion, and each hospital's agent data for
        that cohort (``data/<hospital>/agent_data/<hospital>_<cohort>_agent.json``). A custom department info or
        symptom file is always checked first (see `check_department_info`, `check_symptom_map`): the symptom file
        (or the packaged one) must hold diseases of every department of the hospitals.

        Args:
            sanity_check (bool, optional): Whether to check each cohort against its hospital (see
                                           `AgentDataBuilder.validate`). Defaults to True.
            convert_to_fhir (bool, optional): If True, converts data into FHIR resources (with `dataset_dir`, only the
                                              new cohort's patients). Defaults to False.
            build_agent_data (bool, optional): If True, generates agent simulation data. Defaults to True.
            department_info_path (Optional[str], optional): Department info file the hospitals draw departments,
                                                            specialties and tests from; the packaged
                                                            ``department.json`` if None. Defaults to None.
            symptom_file_path (Optional[str], optional): Symptom file the cohorts draw diseases from; the packaged
                                                         ``symptom.json`` if None. Defaults to None.
            dataset_dir (Optional[str], optional): A dataset built before: another cohort is drawn for each of its
                                                   hospitals and added to it (its settings saved as
                                                   ``args_<cohort>.yaml``); no new dataset is made. Defaults to None.
            cohort (bool, optional): If False, only the hospitals are synthesized (a dataset to add cohorts to later,
                                     with `dataset_dir`). Defaults to True.

        Returns:
            Information: ``hospital``, ``cohort`` and ``agent_data`` (the files, in hospital order) and ``fhir_data``
                         (FHIR resources); each None when not built.

        Raises:
            ValueError: If `dataset_dir` is given without a cohort, holds no hospital (or none with tests when
                        follow-ups are requested), or if the department info or symptom file is unusable.
            FileExistsError: If the hospitals of `dataset_dir` already have a cohort of this name.
        """
        all_resource_list, cohort_paths, agent_data_list = None, None, None
        cohort_synthesizer = self.task.cohort_synthesizer
        if dataset_dir is not None and not cohort:
            raise ValueError(colorstr("red", "Adding to a dataset (`dataset_dir`) draws a cohort; `cohort=False` leaves nothing to do."))
        if department_info_path is not None and dataset_dir is None:
            errors, warnings = check_department_info(json_load(department_info_path), self.config, self.task.with_follow_up)
            self._report(department_info_path, errors, warnings)

        # Hospitals: a new dataset, or those of a dataset made before
        try:
            if dataset_dir is None:
                hospital_synthesizer = HospitalSynthesizer(self.config, with_follow_up=self.task.with_follow_up)
                self._save_dir = hospital_synthesizer.save_dir
                log(f'Data saving directory: {colorstr(self._save_dir)}')
                hospital_paths = hospital_synthesizer.synthesize(department_info_path)
            else:
                self._save_dir = Path(dataset_dir)
                hospital_paths = sorted(p for p in (self._save_dir / 'data').glob('*/*.json') if p.stem == p.parent.name)
                if not hospital_paths:
                    raise ValueError(colorstr("red", f"No hospital in {self._save_dir / 'data'} (data/<hospital>/<hospital>.json)."))
                for path in hospital_paths:
                    if self.task.with_follow_up and not json_load(path).get('test'):
                        raise ValueError(colorstr("red", f"{path} has no tests, so it cannot take follow-up patients."))
                taken = [str(p.parent / 'cohort' / f'{cohort_synthesizer.name}.json') for p in hospital_paths
                         if (p.parent / 'cohort' / f'{cohort_synthesizer.name}.json').exists()]
                if taken:
                    raise FileExistsError(f'Cohort {cohort_synthesizer.name} already exists ({taken[0]}); change `n_patients` or `cohort_seed`.')
        except Exception:
            log("Hospital synthesis failed.", level="error")
            raise

        if cohort:
            # The diseases patients are drawn from must cover every department of the hospitals
            departments = {d for path in hospital_paths for d in json_load(path)['department']}
            errors, warnings = check_symptom_map(load_symptom_map(symptom_file_path), departments)
            self._report(symptom_file_path or 'the packaged symptom.json', errors, warnings)
            if dataset_dir is not None:
                yaml_save(self._save_dir / f'args_{cohort_synthesizer.name}.yaml', self.config)
                log(f"Adding cohort `{cohort_synthesizer.name}` to the {len(hospital_paths)} hospitals of {self._save_dir}", color=True)

            # Patient cohorts
            try:
                cohort_paths = cohort_synthesizer.synthesize(hospital_paths, symptom_file_path)
            except Exception:
                log("Cohort synthesis failed.", level="error")
                raise

            # Check each cohort against its hospital
            if sanity_check:
                for hospital_path, cohort_path in zip(hospital_paths, cohort_paths):
                    errors, warnings = AgentDataBuilder.validate(json_load(hospital_path), json_load(cohort_path), symptom_file_path)
                    if errors:
                        raise ValueError(colorstr("red", f"{cohort_path}: {errors[:10]}"))
                    for warning in warnings:
                        log(f"{cohort_path.name}: {warning}", level='warning')

        # FHIR conversion
        if convert_to_fhir:
            converter = DataConverter(list(zip(hospital_paths, cohort_paths or [None] * len(hospital_paths))))
            try:
                # Another cohort's patients go to their own folder: names may repeat across cohorts
                all_resource_list = converter(
                    self._save_dir / 'fhir_data' if dataset_dir is None else self._save_dir / 'fhir_data' / cohort_synthesizer.name,
                    sanity_check,
                    hospital_resources=dataset_dir is None,
                )
                log("Data FHIR conversion completed successfully", color=True)
            except Exception:
                log("Data FHIR conversion failed.", level='error')
                raise

        # Build data for agent simulation
        if build_agent_data and cohort:
            try:
                agent_data_list = [AgentDataBuilder.build_file(str(h), str(c), symptom_file_path)
                                   for h, c in zip(hospital_paths, cohort_paths)]
                log("Agent data generation completed successfully", color=True)
            except Exception:
                log("Agent data generation failed.", level='error')
                raise

        return Information(
            hospital=hospital_paths,
            cohort=cohort_paths,
            fhir_data=all_resource_list,
            agent_data=agent_data_list,
        )


    @staticmethod
    def _report(source: str, errors: list[str], warnings: list[str]) -> None:
        """
        Log a custom file's warnings, or stop on its errors.

        Args:
            source (str): The file checked.
            errors (list[str]): Its errors.
            warnings (list[str]): Its warnings.

        Raises:
            ValueError: If there is any error.
        """
        if errors:
            listed = '\n'.join(f'  - {e}' for e in errors[:20])
            more = f'\n  ... and {len(errors) - 20} more' if len(errors) > 20 else ''
            raise ValueError(colorstr("red", f"{source} cannot be used ({len(errors)} problem(s)):\n{listed}{more}"))
        for warning in warnings:
            log(f'{source}: {warning}', level='warning')


    def upload_to_fhir(self,
                       fhir_data_dir: str,
                       fhir_url: Optional[str] = None) -> None:
        """
        Upload synthesized FHIR resources to the specified FHIR server.

        Args:
            fhir_data_dir (str): Directory containing FHIR resource JSON files (e.g., practitioner, practitionerrole, schedule, slot).
            fhir_url (Optional[str], optional): Base URL of the FHIR server (None -> the config's `fhir_url`). Defaults to None.
        """
        # Initialize FHIR URL and manager
        if not fhir_url:
            fhir_url = self.fhir_url
        assert fhir_url != None, colorstr("red", 'Please double check the FHIR URL')
        
        if not fhir_url.endswith('fhir'):
            fhir_url = os.path.join(fhir_url, 'fhir')

        fhir_manager = FHIRManager(fhir_url)

        # FHIR resources
        fhir_data_dir = Path(fhir_data_dir)
        fhir_resources_dirs = [fhir_data_dir / resource for resource in ['practitioner', 'practitionerrole', 'schedule', 'slot']]

        # Upload resources to FHIR
        for path in fhir_resources_dirs:
            files = get_files(path, ext='json')
            error_files = list()

            for file in files:
                resource_data = json_load(file)
                resource_type = resource_data.get('resourceType')
                if 'id' not in resource_data:
                    resource_data['id'] = random_uuid(False)
                
                response = fhir_manager.create(resource_type, resource_data)
                if 200 <= response.status_code < 300:
                    log(f"Created {resource_type} with ID {response.json().get('id')}")
                else:
                    error_files.append(file)
            
            if len(error_files):
                log(f'Error files during creating data: {error_files}', 'warning')
