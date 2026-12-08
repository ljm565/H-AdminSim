# H-AdminSim

---
[![DOI](https://img.shields.io/badge/DOI-10.48550/arXiv.2602.05407-red)](https://arxiv.org/abs/2602.05407)
[![PyPI Version](https://img.shields.io/pypi/v/h-adminsim)](https://pypi.org/project/h-adminsim/)
[![Downloads](https://img.shields.io/pypi/dm/h-adminsim?cacheSeconds=86400)](https://pypi.org/project/h-adminsim/)

* Paper: [H-AdminSim: A Multi-Agent Simulator for Realistic Hospital Administrative Workflows with FHIR Integration
](https://arxiv.org/abs/2602.05407) (Best Paper Award)
* Project Page: https://ljm565.github.io/h_adminsim_project/
* PyPI Package: https://pypi.org/project/h-adminsim/

&nbsp;

---
## Recent updates 📣
* *v2.0.0 (November 2026)*: Added follow-up visit (test and consultation) scheduling simulation and a multi-agent administrative staff. **Contains breaking API changes** ([migration guide](#migrating-from-v1x)).
    * Added follow-up visit data synthesis (diagnostic tests, test devices, and device schedules) and the `OutpatientFollowUpScheduling` task.
    * Added follow-up patient scheduling preferences (`throughput_max`, `visit_min`, `stay_min`, `indifferent`) with occupation-based unavailable times.
    * Added staff-side negotiation policies that steer follow-up patients toward hospital-efficient schedules, plus urgent-patient capacity protection.
    * Replaced the single admin staff agent with a multi-agent system (`HospitalMAS`): an orchestrator routes each conversation to task-specific staff agents.
    * `Simulator` now takes a `task` dictionary and can run first-visit and follow-up tasks together or separately.
    * Added FHIR integration for test schedules, and resume support for follow-up simulations.
    * `Evaluator` now covers both first-visit and follow-up (negotiation and capacity protection) evaluations.
* *v1.2.4&mdash;v1.2.6 (April 2026)*: Improved scheduling simulation realism and stability.
* *v1.2.3 (April 2026)*: Add support for custom department and disease-symptom data.
    <!-- * Added `--department_info_path` and `--disease_symptom_file_path` arguments to allow users to plug in custom department and disease-symptom data in standalone mode.
    * Fixed minor bugs. -->
* *v1.2.1, v1.2.2 (April 2026)*: Update license to Apache License 2.0.
* *v1.2.0 (April 2026)*: Bug fixes and simulation improvements.
* *v1.1.0 (March 2026)*: Merge administrative simulation code from `patientsim` into `h-adminsim`.
* *v1.0.5 (March 2026)*: Minor improvements.
* *v1.0.4 (March 2026)*: Simulation improvements.
* *v1.0.3 (February 2026)*: Update error exception codes for observable traceback.
* *v1.0.2 (February 2026)*: Update dependencies for stable simulation.
* *v1.0.1 (February 2026)*: H-AdminSim now supports concurrent simulation and open-source tool calling.
* *v1.0.0 (February 2026)*: H-AdminSim package has been released.
<!-- * *v0.7.2 (December 2025)*: Rule-based and tool calling-based scheduling logics have been supported.
* *v0.7.1 (November 2025)*: Self-corrective feedback logic has been supported.
* *v0.7.0 (October 2025)*: Simulation has been improved reflecting feedbacks from experts.
* *v0.6.0 (September 2025)*: Simulation has been improved reflecting feedbacks from experts. -->
<!-- * *August 2025 (v0.5.2)*: We has supported vLLM inference of the Hugging Face models.
* *August 2025 (v0.5.1)*: Now you can easily set the virtual environment using Poetry.
* *August 2025 (v0.5.0)*: We integrated the FHIR server to retrieve hospital information during hospital administration office agent simulation. -->
<!-- * *July 2025 (v0.4.2)*: We have supported LangChain's JsonOutputParser funtion as well as naive LLM API methods.
* *July 2025 (v0.4.1)*: Add functionality to schedule appointments based on the hospital's current time (the time the patient contacted for booking).
* *July 2025 (v0.4.0)*: Added a hospital simulation environment to enable rescheduling based on patient priority, flexibility, and other constraints.
* *July 2025 (v0.3.1)*: Added agent results evaluation codes.
* *July 2025 (v0.3.0)*: This repository has supported Gemini- and GPT-based LLM agent task testing: 'department', 'schedule', 'fhir_resource', 'fhir_api'.
* *June 2025 (v0.2.2)*: Added *PractitionerRole* resource type and function to make more realistic data.
* *June 2025 (v0.2.1)*: Fixed *Appointment* resource type error and added function to show failed files during creating data to FHIR.
* *June 2025 (v0.2.0)*: Added function to map synthetic data to some *workflow* resource types in FHIR.
* *June 2025 (v0.1.2)*: The data synthesis speed has been improved, and a sanity check feature has been added during synthesis.
* *June 2025 (v0.1.1)*: Added random patient data synthesizing codes and completed sanity check.
* *June 2025 (v0.1.0)*: Added random hospital data synthesizing codes and completed sanity check.
* *June 2025 (v0.0.5)*: Enhanced and fixed the FHIR manager operations.
* *June 2025 (v0.0.4)*: Updated documents (environment setting, CRUD guides)
* *June 2025 (v0.0.3)*: Now we has supported FHIR CRUD.
* *June 2025 (v0.0.2)*: Created chat demo `README.md`.
* *June 2025 (v0.0.1)*: Created chat demo codes using FastAPI communication. -->

&nbsp;

&nbsp;

---


## Overview 📚
H-AdminSim is an official Python package for simulating interactions between hospital administrative staff and outpatients (first-visit and follow-up) using LLM agents.
It provides a standardized evaluation testbed for assessing LLM performance across key administrative tasks across multiple care levels (primary, secondary, and tertiary), with optional [FHIR](https://www.hl7.org/fhir/) integration and support for heterogeneous deployment environments, allowing flexible simulation workflows tailored to diverse hospital systems.

Large hospitals often handle 10,000+ outpatient encounters per day, and prior reports indicate limited specialization among administrative staff despite high workload.
H-AdminSim is designed to help address these challenges by offering a realistic, reproducible simulation environment that supports future hospital automation and LLM-assisted administrative workflows.


&nbsp;



### 1. Care level-specific data synthesis
We provide [configuration examples](https://github.com/ljm565/H-AdminSim/blob/master/src/h_adminsim/assets/configs/) for simulating primary, secondary, and tertiary care settings.
Each configuration reflects key characteristics of its hospital level:

* Hospital time granularity: `tertiary` < `secondary` = `primary` (coarser in lower levels)
* Number of departments: `primary` < `secondary` < `tertiary`
* Number of physicians: `primary` < `secondary` < `tertiary`
* Patient referral rate: `primary` < `secondary` < `tertiary`
* Proportion of patients with preferred `physician`/`date`: `primary` < `secondary` = `tertiary`

You may also define your own conditions using a custom configuration file (e.g., [data_synthesis.yaml](https://github.com/ljm565/H-AdminSim/blob/master/config/data_synthesis.yaml))


&nbsp;

### 2. Hospital Administration Simulation
#### 2.1. Patient Intake Simulation
We extend the previously emergency department-focused [PatientSim](https://github.com/ljm565/patientsim-pkg) to enable realistic conversations between administrative staff and first-visit outpatients with diverse backgrounds.
* **Disease profile**: One of 194 disease–symptom pairs across 9 internal-medicine departments (`gastroenterology`, `cardiology`, `pulmonology`, `endocrinology/metabolism`, `nephrology`, `hematology/oncology`, `allergy`, `infectious diseases`, `rheumatology`)
* **Medical referral status**: Dialogue flow adapts based on whether the patient has a referral
* **Tasks**: Department recommendation, information extraction, structured data construction


#### 2.2. Appointment Scheduling Simulation
We simulate realistic scheduling interactions between administrative staff and patients, reflecting diverse scheduling behaviors and hospital-level constraints.
* **Time flow**: Users can define the simulation period and starting point, enabling the agent to perform time-related tasks based on the progression of simulated time.
* **Patient preferences**: `ASAP` (earliest slot), `physician` (specific physician requested), `date` (preferred date range start)
* **Random requests**: `cancellation`, `rescheduling`
* **Tasks**: New appointment scheduling, rescheduling, schdule cancellation


#### 2.3. Follow-up Visit Scheduling Simulation
After the first visit, patients often need several diagnostic tests before a follow-up consultation. We simulate how administrative staff book these test sequences on shared test devices.
* **Test scheduling**: Each patient needs several tests (possibly from other departments). The tests must be booked on limited test devices, followed by a consultation with the attending physician.
* **Patient preferences**: `throughput_max` (get results as early as possible), `visit_min` (fewest hospital visit days), `stay_min` (least waiting between tests), `indifferent` (no preference)
* **Patient constraints**: Occupation-based unavailable times and home-to-hospital distance
* **Staff negotiation**: Configurable policies decide when the staff tries to move a patient from their own preference toward a more hospital-efficient schedule.
* **Capacity protection**: Optionally holds back part of each test's capacity for `urgent` patients
* **Tasks**: Follow-up test and consultation scheduling, rescheduling, schedule cancellation


#### 2.4. Multi-Agent Administrative Staff
The administrative staff is a multi-agent system (`HospitalMAS`). An orchestrator agent reads each patient message and routes it to the staff agent for that task (`first_visit_intake`, `first_visit_scheduling`, or `follow_up_visit_scheduling`). After intake, the conversation is handed over to first-visit scheduling.


#### 2.5. FHIR Integration
We provide optional support for integrating with FHIR, allowing the simulator to operate flexibly across heterogeneous hospital environments as long as FHIR-compatible data is available. For instructions on running a FHIR server, please refer to the [FHIR Server Execution](https://github.com/ljm565/fhir_server) repository.

&nbsp;

&nbsp;

---
## Quick Starts 🚀
### 1. Installation
```bash
pip install h_adminsim
```
```python
import h_adminsim
print(h_adminsim.__version__)
```

&nbsp;

### 2. Environment Variables
Before using the LLM API, you need to provide the API key (or the required environment variables for each model) either directly or in a `.env` file.
```bash
# For GPT API without Azure
OPENAI_API_KEY=${YOUR_OPENAI_KEY}

# For Gemini API
GOOGLE_API_KEY=${YOUR_GEMINI_API_KEY}
```

&nbsp;

### 3. Simulation
```python
from h_adminsim.pipeline import DataGenerator, Simulator, HospitalMAS
from h_adminsim.task.opfv_task import OutpatientFirstIntake, OutpatientFirstScheduling
from h_adminsim.task.opfu_task import OutpatientFollowUpScheduling
from h_adminsim.utils.mas_utils import init_mas_system

# 1. Data synthesis (first-visit + follow-up visit)
data_generator = DataGenerator(task=['first_visit', 'follow_up_visit'])
output = data_generator.build(convert_to_fhir=True)
agent_data = output.agent_data     # one agent data file per hospital
output_dir = data_generator.save_dir / 'simulation_results'

# 2. Administrative staff MAS (orchestrator + one staff agent per task)
staff_mas = HospitalMAS(
    init_mas_system(
        orchestrator_model='gpt-5-mini',
        orchestrator_vllm_endpoint=None,
        first_visit_intake_model='gpt-5-mini',
        first_visit_scheduling_model='gpt-5-mini',
        follow_up_visit_scheduling_model='gpt-5-mini',
    )
)

# 3. Tasks (keys must be each task's `name`)
task = {
    'first_visit_intake': OutpatientFirstIntake(
        patient_model='gpt-5-nano',
        admin_staff_mas=staff_mas,
    ),
    'first_visit_scheduling': OutpatientFirstScheduling(
        patient_model='gpt-5-nano',
        admin_staff_mas=staff_mas,
    ),
    'follow_up_visit_scheduling': OutpatientFollowUpScheduling(
        patient_model='gpt-5-nano',
        admin_staff_mas=staff_mas,
    ),
}

# 4. Simulation
simulator = Simulator(task=task)
simulator.run(
    simulation_data_path=agent_data,
    output_dir=output_dir,
    resume=False,
    verbose=True
)
```

&nbsp;

&nbsp;

---
## Components Details ⚙️
### 1. Data synthesis
A dataset holds a folder per hospital and optionally `fhir_data/`:
```
<project>/<data_name>/
├── args.yaml                                   # the synthesis config (args_<cohort>.yaml for each cohort added later)
└── data/
    └── hospital_0/
        ├── hospital_0.json                     # departments, doctors, tests and test devices, with their fixed schedules
        ├── cohort/cohort_n300_s9999.json       # the hospital's patients, named by `n_patients` and `cohort_seed`
        └── agent_data/hospital_0_cohort_n300_s9999_agent.json   # the two together, ready to simulate
```
Hospitals and patients are drawn separately, so the number of patients is set directly (`hospital_data.n_patients`): the first-visit patients are split over the departments in proportion to their capacity (free consultation slots), then over each department's doctors at random in the same proportion; a `follow_up_visit.ratio` share of them also need tests (a combination that fits the calendar: the patient's department first, other departments with `cross_department_test_prob`, each test after those it depends on) and a follow-up.
How loaded the doctors and devices will be is reported when a simulation starts, with its own settings (see the simulation's load warnings); to check a cohort beforehand, `h_adminsim.tools.load_estimator.cohort_loads(hospital, cohort)` gives each department, doctor and test's load (bookings over free slots) with the default clock, and with follow-ups each doctor's load by the past first visits a follow-up-only run seeds.
```python
from h_adminsim.pipeline import DataGenerator

# 1. Generator Initialization
# 1.1. Default usaage
data_generator = DataGenerator()    # Default: primary care
# data_generator = DataGenerator(care_level='secondary') # For secondary care
# data_generator = DataGenerator(care_level='tertiary')  # For tertiary care

# 1.2. You can synthesize data with your own configuration
data_generator = DataGenerator(config='data_config.yaml')

# 1.3. Follow-up visit data (diagnostic tests and test devices) on top of the first-visit data
# ('first_visit' is added automatically when only 'follow_up_visit' is given)
data_generator = DataGenerator(task=['first_visit', 'follow_up_visit'], care_level='tertiary')


# 2. Synthesizing Data
# 2.1. Default usage
data_generator.build()

# 2.2. When you want the synthesized data returned along with its FHIR-converted version (optional)
data_generator.build(convert_to_fhir=True)

# 2.3. Using Custom Hospital Data
# (For the expected file format, see the examples below.) Custom files are always checked first
# (`h_adminsim.tools.custom_data.check_department_info` / `check_symptom_map`): an unusable file stops the build with
# its problems listed, and the symptom file (or the packaged one) must have diseases of every department of the hospitals.
data_generator.build(
    department_info_path="department_info.json",
    symptom_file_path="disease_symptom_pair.json",
)

# 2.4. Another patient cohort for the hospitals of a dataset synthesized before (after changing `n_patients` or
# `cohort_seed`): it is added next to each hospital's other cohorts (`cohort/` and `agent_data/`); no new dataset is made
data_generator.build(dataset_dir='synthetic_data/hospital_small')

# 2.5. The hospitals only (CLI: --hospitals_only), to add cohorts later with `dataset_dir` (the same seeds give the
# same patients as a build with the cohort)
data_generator.build(cohort=False)

# 2.6. When you want to upload the synthesized data to your own FHIR server (optional)
# Provide your FHIR server URL
data_generator.upload_to_fhir(
    fhir_data_dir=data_generator.save_dir / "fhir_data",
    fhir_url=${FHIR_URL},
)       
```
<details>
<summary>Configuration example for data synthesis</summary>

```yaml
# Base
seed: 9999
cohort_seed: 9999              # Seed of the patient cohorts: change it (or n_patients) to draw other patients for the same hospitals

# FHIR server url
fhir_url: http://localhost:8080/fhir    # Optional: set your FHIR server URL here

# Data configs
project: ./synthetic_data/
data_name: hospital_small    # Output: ./synthetic_data/hospital_small/data/<hospital>/{<hospital>.json,cohort/,agent_data/}
hospital_data:
    hospital_n: 10           # Number of hospitals to synthesize
    n_patients: 300        # First-visit patients drawn for each hospital (split over departments by capacity)
    start_date:
        min: 2025-03-17      # ISO format: YYYY-MM-DD
        max: 2025-09-21      
    days: 7                  # Simulation period (in days)
    interval_hour: 0.25      # Time unit expressed in hours
    start_hour:              # Possible hospital opening hours
        min: 9
        max: 10
    end_hour:                # Possible hospital closing hours
        min: 18
        max: 19
    department_per_hospital:
        min: 7
        max: 9
    doctor_per_department:
        min: 1
        max: 1
    working_days:                   # Number of days each doctor works within `days`, randomly assigned. Scaled up by the same ratio when `doctor_schedule_extra_days_after` extends the window
        min: 3
        max: 4
    doctor_capacity_per_hour:
        min: 1
        max: 4
    doctor_has_schedule_prob: 0     # Probability that a doctor has at least one fixed schedule
    schedule_coverage_ratio:        # Proportion of fixed schedules relative to total working hours
        min: 0.4
        max: 0.6
    first_visit:
        preference:
            type: ['asap', 'doctor', 'date']    # Types of patient scheduling preferences
            probs: [0.4, 0.4, 0.2]              # Probability distribution for each preference type
        symptom:
            type: ['simple', 'with_history']    # 'simple' = no referral; 'with_history' = referral case
            probs: [0.7, 0.3]                   # Probability distribution for symptom types
        valid_from_offset_days:                 # A `date` patient asks for a date this many days after their call
            min: 1
            max: 3
    follow_up_visit:
        doctor_schedule_extra_days_before: 7    # Clinic days added before `start_date`, holding each patient's prior first visit. Must exceed `booking_days_before_simulation` (simulation config)
        doctor_schedule_extra_days_after: 7     # Clinic days added after `end_date`, so a late follow-up consultation still has a clinic day. Tests and the simulation clock stay within `days`
        n_machines_per_test:
            min: 1
            max: 3
        test_per_department:
            min: 1
            max: 6
        test_has_schedule_prob: 0.2             # Probability that a test has at least one fixed schedule
        test_fixed_schedule_ratio:              # Proportion of a test's fixed schedules relative to total working hours
            min: 0.02
            max: 0.05
        test_day_closed_prob: 0.4
        test_per_patient:
            trial: 20
            min: 1
            max: 4
        cross_department_test_prob: 0.2             # Probability of tests from other departments
        ratio: 0.3                                      # Share of the first-visit patients who also get a follow-up visit
        preference:
            type: ['throughput_max', 'visit_min', 'stay_min', 'indifferent']    # Types of patient preferences.
```
</details>
<details>
<summary>Patient cohort format (to write your own cohort)</summary>

A cohort goes with one hospital file (`data/<hospital>/cohort/<name>.json` next to `data/<hospital>/<hospital>.json`); to simulate your own, add it with `AgentDataBuilder.add_cohort(hospital_path, cohort, name)`, which checks it against the hospital (`AgentDataBuilder.validate`: unknown doctors or tests, tests before their dependencies, malformed fields or diseases), saves it and builds its agent data (`data/<hospital>/agent_data/<hospital>_<name>_agent.json`); then list that file under `agent_data` (see the simulation config below). A patient without a `symptom` gets a disease of their department drawn from the symptom file (`symptom_file_path`, else the packaged one), which must have that department.
```json
{
    "seed": 9999,
    "patient": {
        "Jane Doe": {
            "gender": "female",
            "telecom": [{"system": "phone", "value": "010-1234-5678", "use": "mobile"}],
            "birthDate": "1985-04-02",
            "identifier": [{"value": "850402-2345678", "use": "official"}],
            "address": [{"type": "postal", "text": "12, Example-ro, Seoul", "use": "home"}],
            "occupation": "Teacher",
            "distance": "near",
            "first_visit": {
                "department": "cardiology",
                "attending_physician": "Dr. John Smith",
                "preference": ["date", "asap"],
                "symptom_level": "simple",
                "valid_from_offset_days": 2
            },
            "follow_up_visit": {
                "required_tests": ["IMCAR-T02", "IMCAR-T04"],
                "preference": ["visit_min", "throughput_max"],
                "unavailable": null
            }
        }
    }
}
```
* `first_visit.attending_physician` must be a doctor of `first_visit.department`. With a `date` preference, give `valid_from_offset_days` (the patient asks for a date that many days after their call) or a fixed `valid_from` (ISO date).
* `first_visit.symptom` (a disease of the department, as in the symptom file) is optional: without it, one is drawn from the patient's name and the cohort's `seed`, so the same cohort always gives the same agent data.
* `follow_up_visit` is optional; `required_tests` are the hospital's test codes in order, each after the tests it depends on. A follow-up whose tests do not fit even an empty calendar is warned about (its tests are deferred in the simulation).
</details>
<details>
<summary>Custom data examples</summary>

* `department_info.json`
>```json
>{   
>    "metadata": {
>        "reference": "https://emergency.or.kr/bbs/general-notice/2513"
>    },
>    "specialty": {
>        "internal medicine": {
>            "code": "IM",
>            "subspecialty": {
>                "gastroenterology": {
>                    "code": "IMGAS",
>                    "field": [
>                        "Hepatology",
>                        "Pancreatobiliary Medicine",
>                        "Inflammatory Bowel Disease"
>                    ]
>                },
>                "cardiology": {
>                    "code": "IMCAR",
>                    "field": [
>                        "Interventional Cardiology",
>                        "Electrophysiology",
>                        "Heart Failure and Transplantation"
>                    ]
>                }
>            }
>        
>        }
>    }
>}
>```
* `disease_symptom_pair.json`
>It is recommended that this file contains disease-symptom pairs corresponding to the subspecialties defined in `department_info.json`.

>```json
>{
>    "gastroenterology": [
>        {
>            "Acute cholecystitis": {
>                "department": [
>                    "gastroenterology"
>                ],
>                "symptom": [
>                    "Sudden sharp pain in the upper right side of the abdomen that spreads towards the right shoulder",
>                    "Tender abdomen",
>                    "Worsening pain with deep breathing",
>                    "Persistent pain",
>                    "High temperature (fever)",
>                    "Nausea and vomiting",
>                    "Sweating",
>                    "Loss of appetite",
>                    "Yellowing of the skin and whites of the eyes (jaundice)",
>                    "Bulge in the abdomen"
>                ]
>            }
>        }
>    ],
>    "cardiology": [
>        {
>            "Abdominal aortic aneurysm": {
>                "department": [
>                    "cardiology"
>                ],
>                "symptom": [
>                    "Pulsating feeling in the abdomen, usually near the belly button",
>                    "Persistent back pain",
>                    "Persistent abdominal pain",
>                    "Sudden and severe pain in the abdomen (if ruptured)",
>                    "Pain radiating down into the scrotum (in men, if ruptured)",
>                    "Dizziness (if ruptured)",
>                    "Sweaty and clammy skin (if ruptured)",
>                    "Rapid heartbeat (tachycardia, if ruptured)",
>                    "Shortness of breath (if ruptured)",
>                    "Feeling faint (if ruptured)",
>                    "Loss of consciousness (if ruptured)"
>                ]
>            }
>        }
>    ]
>}
>```
</details>


&nbsp;

### 2. Administrative Staff MAS
Every task gets its staff agent from a shared `HospitalMAS`. Build the MAS first, and include a staff agent for each task you plan to run.
```python
from h_adminsim.pipeline import HospitalMAS
from h_adminsim.utils.mas_utils import init_mas_system

# 2.1. Default usage
# Pass a model only for the tasks you run; tasks set to None get no staff agent
mas_structure = init_mas_system(
    orchestrator_model='gpt-5-mini',            # Routes each patient message to a staff agent
    orchestrator_vllm_endpoint=None,
    first_visit_intake_model='gpt-5-mini',
    first_visit_scheduling_model='gemini-2.5-flash',
    follow_up_visit_scheduling_model='gpt-5-mini',
    intake_max_inference=5,
)
staff_mas = HospitalMAS(mas_structure)
##############################################################

# 2.2. Advanced usage: vLLM
mas_structure = init_mas_system(
    orchestrator_model='meta-llama/Llama-3.3-70B-Instruct',
    orchestrator_vllm_endpoint='http://0.0.0.0:8000',
    first_visit_intake_model='meta-llama/Llama-3.3-70B-Instruct',
    first_visit_intake_vllm_endpoint='http://0.0.0.0:8000',
    first_visit_scheduling_model='meta-llama/Llama-3.3-70B-Instruct',
    first_visit_scheduling_vllm_endpoint='http://0.0.0.0:8000',
)
staff_mas = HospitalMAS(mas_structure)
##############################################################
```
<details>
<summary>Building a custom MAS structure</summary>

`init_mas_system` returns a nested dictionary like the one below. You can build it yourself to use your own agents or descriptions. It must have exactly one root (the orchestrator), and each child node must be named after the task it serves.

```python
from h_adminsim.agent import OrchestratorAgent, IntakeAdminStaffAgent, SchedulingAdminStaffAgent
from h_adminsim.pipeline import HospitalMAS
from h_adminsim.registry import AGENT_DESCRIPTION

mas_structure = {
    'orchestrator': {
        'agent': OrchestratorAgent(model='gpt-5-mini'),
        'description': AGENT_DESCRIPTION['orchestrator'],
        'subagent': {
            'first_visit_intake': {
                'agent': IntakeAdminStaffAgent(model='gpt-5-mini', department_list=None),  # Departments are set per hospital at runtime
                'description': AGENT_DESCRIPTION['first_visit_intake'],
                'next_step': 'first_visit_scheduling',  # Hand over to scheduling once intake is done
            },
            'first_visit_scheduling': {
                'agent': SchedulingAdminStaffAgent(target_task='first_visit_scheduling', model='gpt-5-mini'),
                'description': AGENT_DESCRIPTION['first_visit_scheduling'],
            },
            'follow_up_visit_scheduling': {
                'agent': SchedulingAdminStaffAgent(target_task='follow_up_visit_scheduling', model='gpt-5-mini'),
                'description': AGENT_DESCRIPTION['follow_up_visit_scheduling'],
            },
        },
    }
}
staff_mas = HospitalMAS(mas_structure)
```
</details>

&nbsp;

### 3. Task Initialization
#### 3.1. Patient Intake
```python
from h_adminsim.agent import SupervisorAgent
from h_adminsim.task.opfv_task import OutpatientFirstIntake

# 1. Patient Intake
# 1.1. Default usage (Staff-only)
intake_task = OutpatientFirstIntake(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    intake_max_inference=5,  # Default: up to 5 rounds (10 turns) of dialogue
)
##############################################################

# 1.2. Role separation
# Staff: dialogue handling, Supervisor: data collection and structuring
supervisor_agent = SupervisorAgent(
    target_task='first_visit_intake',
    model='gemini-2.5-flash',
    api_key=${YOUR_API_KEY},  # You may set the API key here instead of using a .env file
)
intake_task = OutpatientFirstIntake(
    patient_model='gemini-2.5-flash',
    admin_staff_mas=staff_mas,
    supervisor_agent=supervisor_agent,
    intake_max_inference=8,
)
##############################################################

# 1.3. Advanced usage: vLLM
# (Staff agents' vLLM endpoints are set in the MAS; see 2.2.)
supervisor_agent = SupervisorAgent(
    target_task='first_visit_intake',
    model='meta-llama/Llama-3.3-70B-Instruct',
    use_vllm=True,              # Use a vLLM-hosted model as the supervisor
    vllm_endpoint='http://0.0.0.0:8000',  # vLLM server endpoint
)
intake_task = OutpatientFirstIntake(
    patient_model='meta-llama/Llama-3.3-70B-Instruct',
    admin_staff_mas=staff_mas,
    supervisor_agent=supervisor_agent,
    intake_max_inference=5,
    patient_vllm_endpoint='http://0.0.0.0:8000',
)
##############################################################
```

&nbsp;

#### 3.2. First-visit Appointment Scheduling
```python
from h_adminsim.task.opfv_task import OutpatientFirstScheduling

# 2. First-visit Appointment Scheduling
# 2.1. Default usage (Tool-calling with reasoning fallbacks)
fv_scheduling_task = OutpatientFirstScheduling(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    schedule_cancellation_prob=0.05,        # Cancellation event
    request_early_schedule_prob=0.1,        # Rescheduling event
    noshow_prob=0.02,                       # No-show: prob. of missing the visit when the clock reaches it
    noshow_rebook_prob=0.5,                 # Prob. that a patient who missed the visit calls to rebook
    preference_rejection_prob=0.3,          # Prob. of rejecting the first-priority scheduling preference
    preference_rejection_prob_decay=0.5,    # Decay factor for the preference rejection prob.
    scheduling_max_inference=5,
    scheduling_strategy='tool_calling',
    fhir_integration=False,
)
##############################################################

# 2.2. LLM reasoning-based scheduling without tool-calling
fv_scheduling_task = OutpatientFirstScheduling(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    scheduling_strategy='reasoning',
    fhir_integration=False,
)
##############################################################

# 2.3. HIS upload via FHIR
fv_scheduling_task = OutpatientFirstScheduling(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    scheduling_strategy='tool_calling',
    fhir_integration=True,
)
##############################################################

# 2.4. Advanced usage: vLLM patient
fv_scheduling_task = OutpatientFirstScheduling(
    patient_model='meta-llama/Llama-3.3-70B-Instruct',
    admin_staff_mas=staff_mas,
    scheduling_strategy='tool_calling',
    patient_vllm_endpoint='http://0.0.0.0:8000',
)
##############################################################
```

&nbsp;

#### 3.3. Follow-up Visit Scheduling
Follow-up scheduling needs data built with `DataGenerator(task=['first_visit', 'follow_up_visit'])`.
```python
from h_adminsim.task.opfu_task import OutpatientFollowUpScheduling

# 3. Follow-up Visit (Test and Consultation) Scheduling
# 3.1. Default usage (no staff negotiation: the staff follows the patient's preference)
fu_scheduling_task = OutpatientFollowUpScheduling(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    schedule_cancellation_prob=0.05,        # Cancellation event
    request_early_schedule_prob=0.075,      # Rescheduling event
    noshow_prob=0.01,                       # No-show: prob. of missing the whole booking when the clock reaches its first appointment
    noshow_rebook_prob=0.5,                 # Prob. that a patient who missed the booking calls to rebook
    preference_rejection_prob=0.3,          # Prob. of rejecting the first-priority scheduling preference
    preference_rejection_prob_decay=0.5,    # Decay factor for the preference rejection prob.
    scheduling_max_inference=5,
    scheduling_strategy='tool_calling',     # ['tool_calling', 'reasoning']
    fhir_integration=False,
)
##############################################################

# 3.2. Staff negotiation and urgent capacity protection, from a policy config file
#      (see config/policy/tau.yaml and config/policy/capacity_protection.yaml)
fu_scheduling_task = OutpatientFollowUpScheduling(
    patient_model='gpt-5-nano',
    admin_staff_mas=staff_mas,
    policy_config=['config/policy/capacity_protection.yaml', 'config/policy/tau.yaml'],   # one file, or several in priority order
)
##############################################################
```
<details>
<summary>Policy config files and negotiation modes</summary>

A policy config file lists policies; the simulation config lists one or more of them under `schedule_task.policy_config` in priority order, and they are copied to `policy/` in the output folder together with the Python code of any `file:` policy. The saved `args.yaml` points `policy_config` at these copies (the original paths are kept under `policy_config_original`), so a run folder can be re-run on its own. Independent policies (e.g. `capacity_protection.yaml` and `tau.yaml`) can therefore live in separate files:
```yaml
schedule_task:
    policy_config:
        - config/policy/capacity_protection.yaml
        - config/policy/tau.yaml
```
One policy file looks like this (a single file may also hold several policies):
```yaml
api_version: 1
policies:
  - id: tau
    source: builtin:result_gain          # τ negotiation
    params: {mode: threshold, negotiation_trigger_threshold: 1.0}
  - id: protection
    source: builtin:capacity_protection  # urgent capacity protection
    params: {ratio: 0.2, horizon_days: 3, release_hours: 24}
```

* `patient-side`: The staff never negotiates and always follows the patient's preference. This is the default when no policy config is given.
* `hospital-side`: The staff negotiates whenever the hospital has anything to gain.
* `threshold`: The staff negotiates once the trigger index reaches `negotiation_trigger_threshold`.

The policies used (source, file hash, and every parameter) are saved under `_metadata.policies` in each result file, so a run can be reproduced from its results. Results from before the policy plugin (with the old `_metadata.policy` block) must be converted before the follow-up evaluator can read them.
</details>

<details>
<summary>Custom policies</summary>

Policies plug into the simulation through two optional hooks: `restrict(ctx)` returns the `(test_code, date)` pairs a patient may not book, and `review(ctx)` returns a `Decision` (`keep`, `auto`, or `negotiate`) for a patient whose preferred schedule differs from the hospital-preferred one. Both receive read-only snapshots (`RestrictContext`, `ReviewContext`). The built-in policies use the same API. A custom policy is a Python file outside the package:
```python
# my_policies/urgent_keep.py
from dataclasses import dataclass
from typing import ClassVar
from h_adminsim.policy import Policy, Decision

@dataclass
class UrgentKeepPolicy(Policy):
    name: ClassVar[str] = 'urgent_keep'
    requires: ClassVar[tuple] = ('patient.urgency',)
    prompt_path: str = 'my_prompt.txt'

    def review(self, ctx):
        return Decision.keep() if ctx.patient['urgency'] == 'urgent' else Decision.negotiate(prompt_path=self.prompt_path)
```
```yaml
# policy.yaml (relative `file:` paths resolve against this file's folder)
api_version: 1
policies:
  - source: file:my_policies/urgent_keep.py:UrgentKeepPolicy
  - source: builtin:capacity_protection
    params: {ratio: 0.2}
```
Several policies may share a hook. `review` policies are asked in priority order (the order of `policy_config` files, then of entries within a file) and the first one that returns a `Decision` decides; a policy returns `None` to abstain and pass the patient to the next one (all abstain → the patient keeps their preference). Every `restrict` policy applies, and their blocked pairs are combined.

What a policy can read:
* `RestrictContext`: `current_time`, `test_capacity`, `test_duration`, `booked_hours` (per `(test_code, date)`), `lead_hours(date)`, and `patient`.
* `ReviewContext`: `preference`, `metrics` (`gpc`, `tcl`, `G`, `R`, `U`, ...), `schedules` (`preferred` and the `throughput_max` counterfactual `hospital`), and `patient`.
* `patient` is the patient's agent-data record: every field of the follow-up ground-truth entry (`department`, `attending_physician`, `preference`, `occupation`, `distance`, `unavailable`, `required_tests`, ...) plus `urgency`, `disease` and `symptoms`. A policy must declare each patient field it reads in `requires` (the built-in `capacity_protection` declares `patient.urgency`); reading an undeclared field raises `PolicyRequirementError`, and a run whose agent data lacks a declared field stops before it starts, so add the field to the data first.
```python
@dataclass
class FarKeepPolicy(Policy):
    name: ClassVar[str] = 'far_keep'
    requires: ClassVar[tuple] = ('patient.distance',)

    def review(self, ctx):
        return Decision.keep() if ctx.patient['distance'] == 'far' else None   # None: let the next policy decide
```

A policy config may also list user-defined negotiation metrics under `metrics`. Each metric turns one negotiation (the same `ReviewContext`, with the built-in metrics) into a value; the values are computed before the `review` policies are asked, appear in their `ctx.metrics[<id>]`, and are saved in each booking's `negotiation_metrics` record. Metric ids may not reuse built-in metric or record names.
```python
@dataclass
class AddedVisitDays(Metric):
    name: ClassVar[str] = 'added_visit_days'

    def compute(self, ctx):
        return len(ctx.schedules['hospital']['test_visit_dates']) - len(ctx.schedules['preferred']['test_visit_dates'])
```
```yaml
metrics:
  - id: added_visit_days
    source: file:custom/visit_cost.py:AddedVisitDays
```

Each booking also records what every `restrict` policy blocked for its tests, as `restrictions: {policy id: [[test_code, date], ...]}`. A policy config may list user-defined evaluations under `evaluations`; each turns a finished run (`RunData`: its bookings, every result record and its metadata) into a JSON-serializable dict, and runs with `evaluate.py -t fu_custom --fu_custom_paths <runs>` (or `Evaluator(..., fu_custom_paths=...)`).
```python
@dataclass
class RestrictionSummary(Evaluation):
    name: ClassVar[str] = 'restriction_summary'

    def evaluate(self, run):
        blocked = {}
        for booking in run.bookings:
            for policy_id, pairs in (booking['restrictions'] or {}).items():
                blocked[policy_id] = blocked.get(policy_id, 0) + bool(pairs)
        return {'bookings': len(run.bookings), 'bookings_blocked': blocked}
```
```yaml
evaluations:
  - id: restriction_summary
    source: file:custom/far_rules.py:RestrictionSummary
```
</details>

&nbsp;

### 4. Simulation
`Simulator` takes a dictionary of tasks keyed by task name. Any combination works, with one rule: when you run intake together with follow-up scheduling, `first_visit_scheduling` must be included too.
```python
from h_adminsim.pipeline import Simulator

# 4. Simulator initialization
# 4.1. Default usage (end-to-end: first-visit intake -> first-visit scheduling -> follow-up scheduling)
# A follow-up patient is scheduled only after their first-visit appointment has finished in simulated time.
simulator = Simulator(
    task={
        'first_visit_intake': intake_task,
        'first_visit_scheduling': fv_scheduling_task,
        'follow_up_visit_scheduling': fu_scheduling_task,
    },
    simulation_start_day_before=3,
    fhir_integration=False,
    fhir_url=None,
    fhir_max_connection_retries=5,
    random_seed=9999,
    call_interval=None,     # (min, max) minutes between patients' calls; None: bookings move the clock (period / patients)
)
##############################################################

# 4.2. FHIR integration
# (If enabled, every scheduling task must be initialized with `fhir_integration=True`)
simulator = Simulator(
    task={
        'first_visit_intake': intake_task,
        'first_visit_scheduling': fv_scheduling_task,
    },
    simulation_start_day_before=3,
    fhir_integration=True,
    fhir_url='http://localhost:8080/fhir',
    fhir_max_connection_retries=5,
    random_seed=9999,
)
##############################################################

# 4.3. Running a subset of tasks
# 4.3.1. First-visit tasks only
simulator = Simulator(
    task={
        'first_visit_intake': intake_task,
        'first_visit_scheduling': fv_scheduling_task,
    },
)

# 4.3.2. Follow-up scheduling only
# Each patient's prior first visit is created automatically as a completed past appointment.
simulator = Simulator(
    task={'follow_up_visit_scheduling': fu_scheduling_task},
)
##############################################################

# 4.4. Concurrent staff: several staff simulate one hospital's patients at once
# Pass a function that builds the tasks with new agents: each staff gets their own tasks and their own HospitalMAS,
# while the hospital (calendar, clock, waiting list) is shared.
def build_tasks():
    staff_mas = HospitalMAS(init_mas_system(...))
    return {
        'first_visit_scheduling': OutpatientFirstScheduling(patient_model='gpt-5-nano', admin_staff_mas=staff_mas),
        'follow_up_visit_scheduling': OutpatientFollowUpScheduling(patient_model='gpt-5-nano', admin_staff_mas=staff_mas),
    }

simulator = Simulator(
    task=build_tasks,
    num_staff=4,          # Staff talking with patients at once (default 1: one patient after another)
    save_interval=10.0,   # Seconds between updates of the result file while the patients are simulated
    staff_log_dir='logs', # Each staff logs to logs/<hospital>_staff_<i>.out (None: all in the main output, tagged)
)
##############################################################
```
<details>
<summary>How concurrent staff share the hospital</summary>

- **Locks on what a booking may touch.** From the dialogue until the booking is made, a first-visit booking holds every doctor of the patient's department, and a follow-up booking holds the attending doctor and the devices of the required tests. Another staff who needs one of them waits; intake and bookings in other departments go on at the same time. The same holds for cancellations, rescheduling, waiting-list updates and no-show rebooking calls, and a patient is handled by one staff at a time.
- **Time.** Each call works at the hospital time it started at, so its proposals are graded against the calendar as that staff sees it; its bookings move the hospital clock on (with a `call_interval`, calls do as they come in). A follow-up is still called only after the patient's first visit has finished.
- **Results.** The result file is rewritten (atomically: never half-written) as calls finish, at most every `save_interval` seconds, and at the end, on an error or on an interruption (which first waits for the calls in progress). Rows follow the order in which the calls finished. `resume=True` works as before.
- **Logs.** With `staff_log_dir`, each staff's calls (dialogues included) are logged to `<staff_log_dir>/<hospital>_staff_<i>.out`, and the main output keeps which staff took which call and when it finished, the results, and the staff's warnings and errors, tagged `[staff i]`. Without it, everything goes to the main output, each staff's lines tagged `[staff i]`.
- **Limits.** Not supported with FHIR integration. A concurrent run is not reproducible from its seed (the order of calls depends on the LLMs' response times); `num_staff=1` runs exactly as before. All staff share the policies, so a custom policy must not keep per-call state on itself.
- **CLI.** Each `agent_data` entry of the simulation config gives its `num_staff` (a folder's hospitals share it). Each hospital file runs in its own worker process (as many as the files, up to the CPUs), with its staff. Worker and staff logs go to `--logging_dir` (default `<output_dir>/logs`).
</details>
<details>
<summary>Clock, load warnings and deferred bookings</summary>

- **Clock.** With `call_interval=(min, max)` (CLI: `call_interval_minutes: {min: , max: }`), the hospital clock moves on by a random gap in that range as each call comes in, and each call is made at its own time; bookings leave the clock as it is. With `None` (`auto`), each booking moves it on by up to the scheduling period divided by the number of patients, as before.
- **Load warnings.** Before each hospital is simulated, the load of each department, doctor and test by the patients it simulates (with `max_patients`, the protection ratio of a `capacity_protection` policy, in a follow-up-only run the past first visits seeded before the clock starts and, with a call interval, the time the calls take to come in) is logged, warned from 0.8. The number of staff does not change it: it changes only how long the run takes.
- **Deferred bookings.** When nothing in the booking period fits a request, the staff says so and that the hospital will contact the patient: nothing is booked, the record's `status` is `deferred`, and it is graded right only when no slot fitted indeed (else `deferred although a slot was available`). A follow-up books the tests that fit and records the rest in `deferred_tests`; with none, it is deferred as a whole. A deferred first visit drops the patient's follow-up. `run_analysis` counts deferrals, by cause (capacity, or the capacity protection).
</details>
<details>
<summary>Simulation config (CLI, <code>config/agent_simulate.yaml</code>)</summary>

```yaml
# Agent data to simulate, one hospital per file. `path`: a file, or a folder (all its `*_agent.json`, e.g. a dataset's
# `data/`, sharing the entry's staff); `num_staff`: staff talking with patients at once. The run keeps a copy
# (`<output_dir>/agent_data`, the given list in `agent_data_original`), which a resume and the evaluations read
agent_data:
  - path: synthetic_data/hospital_small/data/hospital_0/agent_data/hospital_0_cohort_n300_s9999_agent.json
    num_staff: 4
  - path: synthetic_data/hospital_small/data/hospital_1/agent_data/hospital_1_cohort_n300_s9999_agent.json
    num_staff: 1
booking_days_before_simulation: 3
call_interval_minutes: auto       # or {min: 10, max: 20}
```
</details>

&nbsp;
```python
# Run the initialized simulator
simulator.run(
    simulation_data_path='hospital_data/primary/data',     # agent data files or folders (a folder: all its `*_agent.json`)
    output_dir='hospital_data/primary/simulation_results',
    resume=False,   # If the simulation stopped unexpectedly, set resume=True with the same paths
    verbose=True,
)
```

&nbsp;

### 5. Evaluation
```python
from h_adminsim.pipeline import Evaluator

# 5.1. First-visit evaluation (one results directory)
evaluator = Evaluator(
    fv_path='hospital_data/primary/simulation_results',
    model_name='gpt-5-mini',    # Required only for `fv_token`
)
evaluator.evaluate([
    'fv_task',          # Accuracy of each first-visit task
    'fv_department',    # Department recommendation accuracy
    'fv_rounds',        # Average number of intake dialogue rounds
    'fv_token',         # API cost from the token usages
])
##############################################################

# 5.2. Follow-up evaluation (compares runs on the same data with different negotiation settings)
evaluator = Evaluator(
    fu_hospital_side_path='results/hospital_side',      # Run with `mode: hospital-side`
    fu_patient_side_path='results/patient_side',        # Run with `mode: patient-side`
    fu_interpolated_paths=[                             # Runs with `mode: threshold`, in the order to show
        'results/threshold_1',
        'results/threshold_2',
    ],
    fu_protection_paths=[                               # Runs with and without capacity protection
        'results/hospital_side',
        'results/hospital_side_protection_0.2',
    ],
    fu_agent_data_path='hospital_data/primary/simulation_results/agent_data',  # Agent data the runs used (for `fu_protection`); default: each run's own copy (`<results dir>/agent_data`)
    model_name='gpt-5-mini',
)
outputs = evaluator.evaluate(
    ['fu_tau', 'fu_dashboard', 'fu_protection'],
    save=True,      # Save the dashboard and protection results as files
    tau_n=4,        # Number of τ seeds per preference for `fu_tau`
)
taus = outputs['fu_tau']    # τ values to use for the `threshold` runs
##############################################################
```
<details>
<summary>Follow-up evaluation types</summary>

* `fu_tau`: Computes τ (`trigger_temperature_visit`, `trigger_temperature_stay`) values from the `hospital-side` run, to use for the `threshold` runs.
* `fu_dashboard`: Compares the negotiation results across the `hospital-side`, `threshold`, and `patient-side` runs.
* `fu_protection`: Compares the effect of urgent capacity protection across `fu_protection_paths`. Each run's mode and protection ratio are read from its `_metadata`.
* `fu_custom`: Runs user-defined evaluations (the `evaluations` of a policy config, see Custom policies) on `fu_custom_paths`, using each run's own policy snapshot, or `fu_custom_configs` for evaluations written after the runs. Saved as `custom_report.json`.

All runs must share the same hospital operating hours and time unit.
</details>

&nbsp;

### Migrating from v1.x
| v1.x | v2.0.0 |
|---|---|
| `OutpatientFirstIntake(admin_staff_model=...)` | `OutpatientFirstIntake(admin_staff_mas=HospitalMAS(...))` |
| `OutpatientFirstScheduling(admin_staff_model=...)` | `OutpatientFirstScheduling(admin_staff_mas=HospitalMAS(...))` |
| `admin_staff_vllm_endpoint=...` on each task | `*_vllm_endpoint=...` in `init_mas_system(...)` |
| `Simulator(intake_task=..., scheduling_task=...)` | `Simulator(task={'first_visit_intake': ..., 'first_visit_scheduling': ...})` |
| `hospital_data.preference` / `hospital_data.symptom` in the data config | `hospital_data.first_visit.preference` / `hospital_data.first_visit.symptom` |
| `from h_adminsim import SupervisorAgent` | `from h_adminsim.agent import SupervisorAgent` |
| `Evaluator(path).evaluate(['task', 'department', 'rounds'])` | `Evaluator(fv_path=path).evaluate(['fv_task', 'fv_department', 'fv_rounds'])` |
| `agent_test_data: <dataset>/agent_data` in the simulation config | `agent_data: [{path: <agent data file or folder>, num_staff: 1}]` (e.g. `<dataset>/data`); `agent_test_data` is no longer read |
| `agent_simulate.py --num_staff N --num_workers M` | `num_staff` of each `agent_data` entry; one worker per hospital file (up to the CPUs) |
| `<dataset>/agent_data/<hospital>_agent.json` | `<dataset>/data/<hospital>/agent_data/<hospital>_<cohort>_agent.json` |


&nbsp;

&nbsp;



---
## License
This project is licensed under the Apache License 2.0.

&nbsp;

&nbsp;


---
## Citation
For `H-AdminSim` and `PatientSim` outpatient simulation, please cite the following.
```
@inproceedings{lee2026hadminsimmultiagentsimulatorrealistic,
  title         = {H-AdminSim: A Multi-Agent Simulator for Realistic Hospital Administrative Workflows with FHIR Integration}, 
  author        = {Jun-Min Lee and Meong Hi Son and Edward Choi},
  booktitle     = {Proceedings of the Conference on Health, Inference, and Learning (CHIL)},
  year          = {2026},
  eprint        = {2602.05407},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2602.05407}, 
}
```


<!-- 

## More Details on Module Tests 🔍
1. [Getting Started](https://github.com/ljm565/H-AdminSim/blob/master/docs/1_getting_started.md)
2. [How to perform CRUD on FHIR](https://github.com/ljm565/H-AdminSim/blob/master/docs/2_fhir_crud.md)
3. [Hospital Data Synthesis](https://github.com/ljm565/H-AdminSim/blob/master/docs/3_data_synthesis.md)
4. [Agent Simulation](https://github.com/ljm565/H-AdminSim/blob/master/docs/4_agent_test.md) -->

&nbsp;
