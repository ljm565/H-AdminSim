import os
import sys
from sconf import Config
from argparse import ArgumentParser, Namespace
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from h_adminsim.pipeline import DataGenerator



def load_config(config_path: str) -> Config:
    """
    Load a YAML config.

    Args:
        config_path (str): Path to the config file.

    Returns:
        Config: The loaded config.
    """
    config = Config(config_path)
    return config


def main(args: Namespace) -> None:
    """
    Synthesize hospitals (or reuse given ones) and a patient cohort for each (optionally checked and converted to
    FHIR), and build agent data.

    Args:
        args (Namespace): Parsed CLI arguments.
    """
    # Init config
    config = load_config(args.config)
    config.yaml_file = args.config
    
    # Generate data
    data_generator = DataGenerator(
        task=args.type,
        config=config,
    )
    output = data_generator.build(
        sanity_check=args.sanity_check,
        convert_to_fhir=args.convert_to_fhir,
        build_agent_data=True,
        department_info_path=args.department_info_path,
        symptom_file_path=args.disease_symptom_file_path,
        hospital_dir=args.hospital_dir,
    )

    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True, help='Path to the configuration file')
    parser.add_argument('-t', '--type', type=str, required=True, nargs='+', choices= ['first_visit', 'follow_up_visit'], help='Data type to synthesize')
    parser.add_argument('--sanity_check', action='store_true', required=False, help='Check each patient cohort against its hospital')
    parser.add_argument('--hospital_dir', type=str, required=False, default=None, help='Hospital folder of an earlier dataset: its hospitals are reused and only new patient cohorts are drawn')
    parser.add_argument('--convert_to_fhir', action='store_true', required=False, help='Whether convert generated data to FHIR or not')
    parser.add_argument('--department_info_path', type=str, required=False, default=None,
        help='Path to the custom department information file. Recommend to use together with --disease_symptom_file_path.')
    parser.add_argument('--disease_symptom_file_path', type=str, required=False, default=None,
        help='Path to the custom disease-symptom mapping file. Recommend to use together with --department_info_path.')
    args = parser.parse_args()

    main(args)
