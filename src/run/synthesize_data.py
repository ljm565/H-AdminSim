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
    Synthesize a dataset (hospitals, a patient cohort for each and their agent data), or add another cohort to the
    hospitals of an existing dataset (`--dataset_dir`); optionally checked and converted to FHIR.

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
    data_generator.build(
        sanity_check=args.sanity_check,
        convert_to_fhir=args.convert_to_fhir,
        build_agent_data=True,
        department_info_path=args.department_info_path,
        symptom_file_path=args.disease_symptom_file_path,
        dataset_dir=args.dataset_dir,
        cohort=not args.hospitals_only,
    )

    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True, help='Path to the configuration file')
    parser.add_argument('-t', '--type', type=str, required=True, nargs='+', choices= ['first_visit', 'follow_up_visit'], help='Data type to synthesize')
    parser.add_argument('--sanity_check', action='store_true', required=False, help='Check each patient cohort against its hospital')
    parser.add_argument('--dataset_dir', type=str, required=False, default=None, help='An earlier dataset (e.g. synthetic_data_v2/tertiary_fvfu): another patient cohort (named by n_patients and cohort_seed) is drawn for each of its hospitals and added to it')
    parser.add_argument('--hospitals_only', action='store_true', required=False, help='Synthesize the hospitals only (add cohorts later with --dataset_dir)')
    parser.add_argument('--convert_to_fhir', action='store_true', required=False, help='Whether convert generated data to FHIR or not')
    parser.add_argument('--department_info_path', type=str, required=False, default=None,
        help='Path to the custom department information file. Recommend to use together with --disease_symptom_file_path.')
    parser.add_argument('--disease_symptom_file_path', type=str, required=False, default=None,
        help='Path to the custom disease-symptom mapping file. Recommend to use together with --department_info_path.')
    args = parser.parse_args()

    main(args)
