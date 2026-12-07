import os
import random
import shutil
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
from h_adminsim.tools.load_estimator import demands_from_cohort, estimate_load, log_load_report
from h_adminsim.utils import Information, colorstr, log
from h_adminsim.utils.random_utils import random_uuid
from h_adminsim.utils.filesys_utils import get_files, json_load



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
        log(f'Data saving directory: {colorstr(self.task.save_dir)}')


    @property
    def save_dir(self) -> Path:
        """
        Root directory of the synthesized outputs (`hospital`, `cohort`, `agent_data`, `fhir_data`).

        Returns:
            Path: The data saving directory.
        """
        return self.task.save_dir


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
        Build the synthesizers for the requested tasks (which creates the project directory).
        `follow_up_visit` cannot run standalone, so `first_visit` is added automatically when missing.

        Args:
            task (list[str]): Task list for synthesizing data. Valid values: 'first_visit', 'follow_up_visit'.

        Raises:
            ValueError: If `task` is empty or contains unknown values.

        Returns:
            Information: The requested `tasks` set, `save_dir`, and the `hospital_synthesizer` and
                         `cohort_synthesizer` (with follow-ups when requested).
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
        hospital_synthesizer = HospitalSynthesizer(self.config, with_follow_up=with_follow_up)
        return Information(
            tasks=set(task),
            save_dir=hospital_synthesizer.save_dir,
            hospital_synthesizer=hospital_synthesizer,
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
              hospital_dir: Optional[str] = None) -> Information:
        """
        Build the complete data pipeline based on the configured task set: the hospitals (or a copy of given ones),
        a patient cohort for each, then the optional FHIR conversion and agent data.

        Args:
            sanity_check (bool, optional): Whether to check each cohort against its hospital (see
                                           `AgentDataBuilder.validate`). Defaults to True.
            convert_to_fhir (bool, optional): If True, converts data into FHIR resources. Defaults to False.
            build_agent_data (bool, optional): If True, generates agent simulation data. Defaults to True.
            department_info_path (Optional[str], optional): Path to a file containing department information. If provided, it will be used to load names. 
                                                            Defaults to None.
            symptom_file_path (Optional[str], optional): Path to the symptom file the cohorts draw diseases from. Defaults to None.
            hospital_dir (Optional[str], optional): A folder of hospitals synthesized before: they are copied into this
                                                    dataset and only new cohorts are drawn for them. Defaults to None.

        Returns:
            Information: ``hospital`` and ``cohort`` (the saved files), ``fhir_data`` (FHIR resources) and
                         ``agent_data`` (the saved agent data files); each None when not built.

        Raises:
            ValueError: If `hospital_dir` holds no hospital, or none with tests when follow-ups are requested.
        """
        all_resource_list, agent_data_list = None, None
        with_follow_up = 'follow_up_visit' in self.task.tasks
        hospital_out = self.task.hospital_synthesizer.hospital_dir

        # Hospitals: synthesized, or copied from a dataset made before
        try:
            if hospital_dir is None:
                hospital_paths = self.task.hospital_synthesizer.synthesize(department_info_path)
            else:
                hospital_paths = []
                for path in sorted(get_files(hospital_dir, ext='.json')):
                    if with_follow_up and not json_load(path).get('test'):
                        raise ValueError(colorstr("red", f"{path} has no tests, so it cannot take follow-up patients."))
                    hospital_paths.append(Path(shutil.copy(path, hospital_out)))
                if not hospital_paths:
                    raise ValueError(colorstr("red", f"No hospital file in {hospital_dir}."))
                log(f"{len(hospital_paths)} hospitals copied from {hospital_dir}", color=True)
        except Exception:
            log("Hospital synthesis failed.", level="error")
            raise

        # Patient cohorts
        cohort_dir = self.task.save_dir / 'cohort'
        try:
            cohort_paths = self.task.cohort_synthesizer.synthesize(hospital_paths, cohort_dir, symptom_file_path)
        except Exception:
            log("Cohort synthesis failed.", level="error")
            raise

        # How loaded each hospital's doctors and devices are (the simulation warns again with its own settings)
        for hospital_path, cohort_path in zip(hospital_paths, cohort_paths):
            cohort = json_load(cohort_path)
            log_load_report(estimate_load(json_load(hospital_path), demands_from_cohort(cohort)),
                            Path(hospital_path).stem, len(cohort['patient']))

        # Check each cohort against its hospital
        if sanity_check:
            for hospital_path, cohort_path in zip(hospital_paths, cohort_paths):
                errors, warnings = AgentDataBuilder.validate(json_load(hospital_path), json_load(cohort_path))
                if errors:
                    raise ValueError(colorstr("red", f"{cohort_path}: {errors[:10]}"))
                for warning in warnings:
                    log(f"{cohort_path.name}: {warning}", level='warning')

        # FHIR conversion
        if convert_to_fhir:
            converter = DataConverter(hospital_out, cohort_dir)
            try:
                all_resource_list = converter(
                    self.task.save_dir / 'fhir_data', 
                    sanity_check
                )
                log(f"Data FHIR conversion completed successfully", color=True)
            except Exception:
                log("Data FHIR conversion failed.", level='error')
                raise

        # Build data for agent simulation
        if build_agent_data:
            try:
                agent_data_list = AgentDataBuilder.build_all(
                    str(hospital_out), str(cohort_dir), str(self.task.save_dir / 'agent_data'), symptom_file_path,
                )
                log(f"Agent data generation completed successfully", color=True)
            except Exception:
                log("Agent data generation failed.", level='error')
                raise

        return Information(
            hospital=hospital_paths,
            cohort=cohort_paths,
            fhir_data=all_resource_list,
            agent_data=agent_data_list,
        )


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
