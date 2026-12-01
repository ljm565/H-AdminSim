import os
from importlib import resources
from typing import Callable, Optional
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import (
    AgentExecutor,
    create_openai_tools_agent, 
    create_tool_calling_agent, 
)

from h_adminsim.agent.base import BaseAgent
from h_adminsim.tools.scheduling_rule import SchedulingRule, create_tools
from h_adminsim.utils import colorstr, log



class SchedulingAdminStaffAgent(BaseAgent):
    def __init__(self,
                 target_task: str,
                 model: str,
                 api_key: Optional[str] = None,
                 use_vllm: bool = False,
                 vllm_endpoint: Optional[str] = None,
                 system_prompt_path: Optional[str] = None,
                 scheduling_user_prompt_path: Optional[str] = None,
                 tool_calling_prompt_path: Optional[str] = None,
                 sc_tool_calling_prompt_path: Optional[str] = None,
                 prompt_kwargs: dict = {},
                 log_verbose: bool = True,
                 **kwargs):
        """
        Set up the scheduling staff agent.

        Args:
            target_task (str): ``'first_visit_scheduling'`` or ``'follow_up_visit_scheduling'``.
            model (str): The agent's model.
            api_key (Optional[str], optional): API key for the model. Defaults to None.
            use_vllm (bool, optional): Whether to use the vLLM client. Defaults to False.
            vllm_endpoint (Optional[str], optional): vLLM server endpoint. Defaults to None.
            system_prompt_path (Optional[str], optional): Custom system prompt file. Defaults to None.
            scheduling_user_prompt_path (Optional[str], optional): Custom scheduling user prompt file. Defaults to None.
            tool_calling_prompt_path (Optional[str], optional): Custom tool-calling prompt file. Defaults to None.
            sc_tool_calling_prompt_path (Optional[str], optional): Custom scheduling-only tool-calling prompt file.
                                                                   Defaults to None.
            prompt_kwargs (dict, optional): Format arguments per prompt, passed to `_init_prompt`. Defaults to {}.
            log_verbose (bool, optional): Whether to log initialization. Defaults to True.
            **kwargs (Any): Environment settings passed to `BaseAgent` (e.g. greetings and suggestion templates).
        """
        super().__init__(
            model=model,
            api_key=api_key,
            use_vllm=use_vllm,
            vllm_endpoint=vllm_endpoint,
            **kwargs
        )
        
        # Initialize environment
        self.target_task = target_task
        assert self.target_task in ['first_visit_scheduling', 'follow_up_visit_scheduling'], \
            colorstr("red", f"Unsupported target task: {self.target_task}. Supported tasks are `first_visit_scheduling`, and `follow_up_visit_scheduling`.")

        # Initialize prompt
        self._init_prompt(
            system_prompt_path=system_prompt_path, 
            scheduling_user_prompt_path=scheduling_user_prompt_path,
            tool_calling_prompt_path=tool_calling_prompt_path,
            sc_tool_calling_prompt_path=sc_tool_calling_prompt_path,
            **prompt_kwargs
        )
        
        if log_verbose:
            log("Scheduling adminStaffAgent initialized successfully", color=True)
    

    def _init_env(self, **kwargs) -> None:
        """
        Initialize the environment with default settings and the staff's phrase templates.

        Args:
            **kwargs (Any): Overrides for the base settings and the phrase templates (``appn_greet``, ``test_greet``,
                            ``schedule_suggestion``, ...).
        """
        super()._init_env(**kwargs)
        self.appn_greet = kwargs.get('appn_greet', "How would you like to schedule the appointment?")
        self.test_greet = kwargs.get('test_greet', "How would you like to schedule the test?")
        self.schedule_suggestion = kwargs.get('schedule_suggestion', "How about this schedule: {schedule}")
        self.natural_schedule_suggestion = kwargs.get(
            'natural_schedule_suggestion', 
            [
                "Can I schedule an appointment with {doctor} on {date} from {start} to {end}?",
                "Could I book an appointment with {doctor} on {date} from {start} to {end}?",
                "Is it possible to schedule an appointment with {doctor} on {date} from {start} to {end}?",
                "Would it be okay to set up an appointment with {doctor} on {date} from {start} to {end}?",
                "Can we arrange an appointment with {doctor} on {date} from {start} to {end}?",
            ]
        )
        self.test_explanation = kwargs.get('test_explanation', "You should take {test_len} test(s): {test_list}.")
        self.natural_test_explanation = kwargs.get(
            'natural_test_explanation',
            [
                "Before your appointment, you'll need to take {test_len} test(s): {test_list}.",
                "You are scheduled to receive {test_len} test(s) prior to the visit, which are: {test_list}.",
                "Please note that {test_len} test(s) will be required beforehand: {test_list}.",
                "Ahead of your appointment, we'll need to conduct {test_len} test(s): {test_list}.",
                "There are {test_len} test(s) you will need to complete before the appointment: {test_list}.",
            ]
        )
        self.fu_schedule_suggestion = kwargs.get(
            'fu_schedule_suggestion',
            "How about this test schedule: {schedule_summary}"
        )
        self.natural_fu_schedule_suggestion = kwargs.get(
            'natural_fu_schedule_suggestion',
            [
                "Could we book your tests as follows: {schedule_summary}?",
                "Would this test schedule work for you: {schedule_summary}?",
                "Can I schedule your tests like this: {schedule_summary}?",
                "Is this arrangement for your tests okay: {schedule_summary}?",
                "How does this test plan sound: {schedule_summary}?",
            ]
        )
        self.same_fu_schedule_suggestion = kwargs.get(
            'same_fu_schedule_suggestion',
            "This is the same test schedule as suggested before: {schedule_summary}"
        )
        self.natural_same_fu_schedule_suggestion = kwargs.get(
            'natural_same_fu_schedule_suggestion',
            [
                "It turns out the best fit for that is the same schedule I suggested earlier: {schedule_summary}. Shall I keep it?",
                "Given that preference, the arrangement actually stays the same as before: {schedule_summary}. Is that okay?",
                "I checked again, and the schedule that matches what you want is the one we already discussed: {schedule_summary}. Would that be fine?",
                "That actually leads to the same schedule I mentioned earlier: {schedule_summary}. Shall we go with it?",
                "Even with that in mind, the best option remains the same as before: {schedule_summary}. Does that work for you?",
            ]
        )


    def _init_prompt(self, 
                     system_prompt_path: Optional[str] = None, 
                     scheduling_user_prompt_path: Optional[str] = None,
                     tool_calling_prompt_path: Optional[str] = None,
                     sc_tool_calling_prompt_path: Optional[str] = None,
                     **kwargs) -> None:
        """
        Load the staff's system, scheduling user, tool-calling and scheduling-only tool-calling prompts.

        Args:
            system_prompt_path (Optional[str], optional): Path to a custom system prompt file. 
                                                          If not provided, the default system prompt will be used. Defaults to None.
            scheduling_user_prompt_path (Optional[str], optional): Path to a custom user prompt file. 
                                                                   If not provided, the default user prompt will be used. Defaults to None.
            tool_calling_prompt_path (Optional[str], optional): Path to a custom tool calling prompt file. 
                                                                If not provided, the default tool calling prompt will be used. Defaults to None.
            sc_tool_calling_prompt_path (Optional[str], optional): Path to a custom scheduling tool calling prompt file. 
                                                                If not provided, the default scheduling tool calling prompt will be used. Defaults to None.
            **kwargs (Any): Optional format arguments per prompt (``system_prompt``, ``scheduling_user_prompt``,
                            ``tool_calling_prompt``, ``sc_tool_calling_prompt``), each a dict.

        Raises:
            FileNotFoundError: If a specified prompt file does not exist.
        """
        # =====================================================================================
        # Initialilze with the default system prompt
        # =====================================================================================
        if not system_prompt_path:
            if self.target_task == 'first_visit_scheduling':
                prompt_file_name = 'first_visit_scheduling/opfv_schedule_staff_system.txt'
            elif self.target_task == 'follow_up_visit_scheduling':
                prompt_file_name = 'follow_up_visit_scheduling/opfu_schedule_staff_system.txt'
            file_path = resources.files("h_adminsim.assets.prompts").joinpath(prompt_file_name)
            self.system_prompt = file_path.read_text()
        
        # User can specify a custom system prompt
        else:
            if not os.path.exists(system_prompt_path):
                raise FileNotFoundError(colorstr("red", f"System prompt file not found: {system_prompt_path}"))
            with open(system_prompt_path, 'r') as f:
                self.system_prompt = f.read()
        
        # Format the system prompt with any provided keyword arguments
        if kwargs.get('system_prompt'):
            self.system_prompt = self.system_prompt.format(**kwargs.get('system_prompt'))


        # =====================================================================================
        # Initialilze with the default user prompt for scheduling task
        # =====================================================================================
        if not scheduling_user_prompt_path:
            if self.target_task == 'first_visit_scheduling':
                prompt_file_name = 'first_visit_scheduling/opfv_schedule_staff_reasoning.txt'
            elif self.target_task == 'follow_up_visit_scheduling':
                prompt_file_name = 'follow_up_visit_scheduling/opfu_schedule_staff_reasoning.txt'
            file_path = resources.files("h_adminsim.assets.prompts").joinpath(prompt_file_name)
            self.scheduling_user_prompt_template = file_path.read_text()
        
        # User can specify a custom user prompt
        else:
            if not os.path.exists(scheduling_user_prompt_path):
                raise FileNotFoundError(colorstr("red", f"User prompt file not found: {scheduling_user_prompt_path}"))
            with open(scheduling_user_prompt_path, 'r') as f:
                self.scheduling_user_prompt_template = f.read()

        # Format the scheduling user prompt with any provided keyword arguments
        if kwargs.get('scheduling_user_prompt'):
            self.scheduling_user_prompt_template = self.scheduling_user_prompt_template.format(**kwargs.get('scheduling_user_prompt'))


        # =====================================================================================
        # Initialilze with the default tool calling prompt
        # =====================================================================================
        if not tool_calling_prompt_path:
            prompt_file_name = 'scheduling_common/opfvfu_schedule_staff_tool_calling.txt'
            file_path = resources.files("h_adminsim.assets.prompts").joinpath(prompt_file_name)
            self.tool_calling_prompt = file_path.read_text()
        
        # User can specify a custom tool calling prompt
        else:
            if not os.path.exists(tool_calling_prompt_path):
                raise FileNotFoundError(colorstr("red", f"User prompt file not found: {tool_calling_prompt_path}"))
            with open(tool_calling_prompt_path, 'r') as f:
                self.tool_calling_prompt = f.read()

        # Format the tool calling prompt with any provided keyword arguments
        if kwargs.get('tool_calling_prompt'):
            self.tool_calling_prompt = self.tool_calling_prompt.format(**kwargs.get('tool_calling_prompt'))


        # =====================================================================================
        # Initialilze with the only scheduling tool calling prompt
        # =====================================================================================
        if not sc_tool_calling_prompt_path:
            if self.target_task == 'first_visit_scheduling':
                prompt_file_name = 'first_visit_scheduling/opfv_schedule_staff_sc_tool_calling.txt'
            elif self.target_task == 'follow_up_visit_scheduling':
                prompt_file_name = 'follow_up_visit_scheduling/opfu_schedule_staff_sc_tool_calling.txt'
            file_path = resources.files("h_adminsim.assets.prompts").joinpath(prompt_file_name)
            self.sc_tool_calling_prompt = file_path.read_text()
        
        # User can specify a custom scheduling tool calling prompt
        else:
            if not os.path.exists(sc_tool_calling_prompt_path):
                raise FileNotFoundError(colorstr("red", f"User prompt file not found: {sc_tool_calling_prompt_path}"))
            with open(sc_tool_calling_prompt_path, 'r') as f:
                self.sc_tool_calling_prompt = f.read()

        # Format the scheduling tool calling prompt with any provided keyword arguments
        if kwargs.get('sc_tool_calling_prompt'):
            self.sc_tool_calling_prompt = self.sc_tool_calling_prompt.format(**kwargs.get('sc_tool_calling_prompt'))


    def build_agent(self,
                    rule: SchedulingRule,
                    doctor_info: Optional[dict] = None,
                    patient_schedule_list: Optional[list[dict]] = None,
                    gt_idx: Optional[int] = None,
                    only_schedule_tool: bool = False,
                    reschedule_pipeline: Optional[Callable] = None,
                    required_test_codes: Optional[list] = None,
                    test_device_information: Optional[dict] = None,
                    patient_unavailable: Optional[dict] = None) -> AgentExecutor:
        """
        Build a LangChain agent with scheduling tools.

        Args:
            rule (SchedulingRule): An instance of SchedulingRule containing scheduling logic.
            doctor_info (Optional[dict], optional): A dictionary containing information about doctors. Defaults to None.
            patient_schedule_list (Optional[list[dict]], optional): A list of the patient's scheduled appointments. Defaults to None.
            gt_idx (Optional[int], optional): Ground-truth index of the appointment to be cancelled or rescheduled. Defaults to None.
            only_schedule_tool (bool, optional): Whether use only scheduling tools or not. Defaults to False.
            reschedule_pipeline (Optional[Callable], optional): Callable executing the post-retrieval rescheduling pipeline. Defaults to None.
            required_test_codes (Optional[list], optional): Codes of the tests the patient must take. Defaults to None.
            test_device_information (Optional[dict], optional): Test device schedules; with ``required_test_codes`` enables
                                                                the test-scheduling tools. Defaults to None.
            patient_unavailable (Optional[dict], optional): The patient's known test-time unavailability (from a stored
                                                            booking); overrides what the agent passes to the tools. Leave
                                                            None in a live dialogue. Defaults to None.

        Returns:
            AgentExecutor: A LangChain agent executor with the scheduling tools.
        """
        tools = create_tools(
            rule, doctor_info, patient_schedule_list, gt_idx, only_schedule_tool,
            reschedule_pipeline=reschedule_pipeline,
            required_test_codes=required_test_codes,
            test_device_information=test_device_information,
            patient_unavailable=patient_unavailable,
        )
        tool_calling_prompt = self.sc_tool_calling_prompt if only_schedule_tool else self.tool_calling_prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", tool_calling_prompt),
            MessagesPlaceholder("chat_history"),
            ("user", "{input}"),
            ("assistant", "{agent_scratchpad}"),
        ])
        # Gemini series
        if 'gemini' in self.model.lower():
            llm = ChatGoogleGenerativeAI(
                model=self.model,
                temperature=0,
            )
            agent = create_tool_calling_agent(
                llm=llm,
                tools=tools,
                prompt=prompt
            )
        # GPT series
        elif 'gpt' in self.model.lower():
            llm = ChatOpenAI(
                model_name=self.model, 
                temperature=0 if not 'gpt-5' in self.model.lower() else 1,
                api_key=self.client.client.api_key,
                base_url=str(self.client.client.base_url),
                timeout=120,
                max_retries=3,
            )
            agent = create_openai_tools_agent(
                llm=llm,
                tools=tools,
                prompt=prompt
            )
        # vLLM open sources
        else:
            llm = ChatOpenAI(
                model=self.model,
                temperature=0,
                base_url=f"{self.client.vllm_endpoint}/v1",
                timeout=120,
                max_retries=3,
            )
            agent = create_openai_tools_agent(
                llm=llm,
                tools=tools,
                prompt=prompt
            )
    
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            stream_runnable=False,
            verbose=False,
            max_iterations=1,
            return_intermediate_steps=True,
        )
        return executor


    def act(self,
            user_prompt: str,
            using_multi_turn: bool = True,
            verbose: bool = True,
            is_done: bool = False,
            sub_agents: Optional[dict] = None,
            callback: Optional[Callable] = None,
            **kwargs) -> tuple[str, bool]:
        """
        MAS entry point: handle one scheduling turn.

        Args:
            user_prompt (str): The patient utterance for this turn.
            using_multi_turn (bool, optional): Whether to use multi-turn conversation. Defaults to True.
            verbose (bool, optional): Whether to print verbose output. Defaults to True.
            is_done (bool, optional): Caller-supplied termination flag for the fallback path. Defaults to False.
            sub_agents (Optional[dict], optional): Unused; leaf workers have no children. Defaults to None.
            callback (Optional[Callable], optional): A ``callback(user_prompt) -> (reply, is_done)`` performing the
                                                     structured staff turn; when given, the agent delegates to it. Defaults to None.
            **kwargs (Any): Extra arguments passed to the LLM client.

        Returns:
            tuple[str, bool]: ``(reply, is_done)``.
        """
        if callback is not None:
            return callback(user_prompt)
        
        if is_done:
            return self.ROUTE_DONE, True

        reply = self(
            user_prompt,
            using_multi_turn=using_multi_turn,
            verbose=verbose,
            **kwargs
        )
        return reply, is_done
        

    def __call__(self,
                 user_prompt: str,
                 using_multi_turn: bool = True,
                 verbose: bool = True,
                 **kwargs) -> str:
        """
        Run one staff LLM call on the user prompt.

        Args:
            user_prompt (str): The prompt for the staff model.
            using_multi_turn (bool, optional): Whether to use multi-turn conversation. Defaults to True.
            verbose (bool, optional): Whether to print verbose output. Defaults to True.
            **kwargs (Any): Extra arguments passed to the LLM client.

        Returns:
            str: The staff's reply.
        """
        response = self.client(
            user_prompt=user_prompt,
            system_prompt=self.system_prompt,
            using_multi_turn=using_multi_turn,
            verbose=verbose,
            temperature=self.temperature,
            **kwargs
        )
        return response
