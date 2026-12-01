from copy import deepcopy
from typing import Optional
from h_adminsim.tools.data_converter import DataConverter

from h_adminsim.utils.common_utils import personal_id_to_birth_date



class OutpatientTask:
    def __init__(self):
        """
        Initialize the token usage statistics.
        """
        self.reset_token_data()


    @staticmethod
    def noshow_config(prob: float, rebook_prob: float, max_per_patient: int) -> dict:
        """
        A visit type's no-show model, as the environment reads it.

        Args:
            prob (float): Probability that a patient misses a booking, drawn when the clock reaches its first appointment.
            rebook_prob (float): Probability that a patient who missed a booking calls to rebook.
            max_per_patient (int): Bookings of this visit type a patient may miss.

        Returns:
            dict: ``{'prob', 'rebook_prob', 'max_per_patient'}``.

        Raises:
            ValueError: If a probability is outside [0, 1] or `max_per_patient` is below 1.
        """
        if not (0 <= prob <= 1 and 0 <= rebook_prob <= 1):
            raise ValueError(f'No-show probabilities must be in [0, 1], got prob={prob}, rebook_prob={rebook_prob}.')
        if max_per_patient < 1:
            raise ValueError(f'The no-show limit per patient must be at least 1, got {max_per_patient}.')
        return {'prob': prob, 'rebook_prob': rebook_prob, 'max_per_patient': max_per_patient}


    def reset_token_data(self) -> None:
        """
        Reset the token usage statistics of the patient, staff and supervisor agents.
        """
        self.token_stats = {
            'simulation_n': 0,
            'patient_token': {'input':[], 'output': [], 'reasoning': []}, 
            'admin_staff_token': {'input': [], 'output': [], 'reasoning': []}, 
            'supervisor_token': {'input':[], 'output': [], 'reasoning': []}
        }


    def save_token_data(self, 
                        patient_token: Optional[dict] = None, 
                        admin_staff_token: Optional[dict] = None, 
                        supervisor_token: Optional[dict] = None) -> None:
        """
        Append one simulation's API token usage to the statistics.

        Args:
            patient_token (Optional[dict], optional): Patient token information. Defaults to None.
            admin_staff_token (Optional[dict], optional): Administration staff token information. Defaults to None.
            supervisor_token (Optional[dict], optional): Supervisor token information. Defaults to None.
        """
        self.token_stats['simulation_n'] += 1
        if patient_token:
            self.token_stats['patient_token']['input'].extend(patient_token['prompt_tokens'])
            self.token_stats['patient_token']['output'].extend(patient_token['completion_tokens'])
            if 'reasoning_tokens' in patient_token:
                self.token_stats['patient_token']['reasoning'].extend(patient_token['reasoning_tokens'])

        if admin_staff_token:
            self.token_stats['admin_staff_token']['input'].extend(admin_staff_token['prompt_tokens'])
            self.token_stats['admin_staff_token']['output'].extend(admin_staff_token['completion_tokens'])
            if 'reasoning_tokens' in admin_staff_token:
                self.token_stats['admin_staff_token']['reasoning'].extend(admin_staff_token['reasoning_tokens'])

        if supervisor_token:
            self.token_stats['supervisor_token']['input'].extend(supervisor_token['prompt_tokens'])
            self.token_stats['supervisor_token']['output'].extend(supervisor_token['completion_tokens'])
            if 'reasoning_tokens' in supervisor_token:
                self.token_stats['supervisor_token']['reasoning'].extend(supervisor_token['reasoning_tokens'])
    
    
    def get_patient_fhir_resource(self, 
                                  metadata: dict,
                                  department_data: dict,
                                  patient_data: dict,
                                  assigned_department: str) -> dict:
        """
        Generate a FHIR Patient resource based on the provided patient information.

        Args:
            metadata (dict): Hospital metadata information.
            department_data (dict): Hospital department information.
            patient_data (dict): Patient-specific information.
            assigned_department (str): The department to which the patient is assigned.

        Returns:
            dict: The generated FHIR Patient resource.
        """
        fhir_patient = DataConverter.data_to_patient(
            {
                'metadata': deepcopy(metadata),
                'department': deepcopy(department_data),
                'patient': {
                    patient_data['name']: [{
                        'department': assigned_department,
                        'gender': patient_data['gender'],
                        'telecom': [{'system': 'phone', 'value': patient_data['phone_number'], 'use': 'mobile'}],
                        'birthDate': personal_id_to_birth_date(patient_data['personal_id']),
                        'identifier': [{'value': patient_data['personal_id'], 'use': 'official'}],
                        'address': [{'type': 'postal', 'text': patient_data['address'], 'use': 'home'}],
                    }]
                }
            }
        )[0]
        return fhir_patient
    

    def get_appointment_fhir_resource(self,
                                      metadata: dict,
                                      department_data: dict,
                                      schedule_data: dict) -> dict:
        """
        Generate a FHIR Appointment resource based on the provided scheduling information.

        Args:
            metadata (dict): Hospital metadata information.
            department_data (dict): Hospital department information.
            schedule_data (dict): Scheduling information for the patient.
        
        Returns:
            dict: The generated FHIR Appointment resource.
        """
        fhir_appointment = DataConverter.get_fhir_appointment(
            data={
                'metadata': deepcopy(metadata),
                'department': deepcopy(department_data),
                'information': deepcopy(schedule_data)
            }
        )
        return fhir_appointment
    

    def get_test_appointment_fhir_resource(self,
                                           metadata: dict,
                                           department_data: dict,
                                           schedule_data: dict) -> list[dict]:
        """
        Generate FHIR Appointment resources for the tests based on the provided scheduling information.

        Args:
            metadata (dict): Hospital metadata information.
            department_data (dict): Hospital department information.
            schedule_data (dict): Scheduling information for the patient.
        
        Returns:
            list[dict]: The generated FHIR Appointment resources, one per test.
        """
        fhir_appointment = DataConverter.get_fhir_test_appointments(
            data={
                'metadata': deepcopy(metadata),
                'department': deepcopy(department_data),
                'information': deepcopy(schedule_data)
            }
        )
        return fhir_appointment
                                      