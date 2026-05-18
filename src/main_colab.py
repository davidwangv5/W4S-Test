import os
import argparse
import json
import sys
from typing import Optional, Dict, List

# Add current directory to path for local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agent.meta_agent import MetaAgent
from tasks import MGSM_Task, GSMHARD_Task, MBPP_Task, HumanEval_Task
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Check if running in Google Colab
try:
    from google.colab import userdata
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

class ColabSystemOptimizer:
    def __init__(self, 
                 model: str = "meta-llama/Meta-Llama-3-8B-Instruct",
                 task_name: str = "mgsm",
                 max_iter: int = 10,
                 context_window: int = 3,
                 num_of_samples: int = 1,
                 debug_max: int = 3,
                 api_key: Optional[str] = None,
                 temperature: float = 0.5,
                 port: int = 8000,
                 use_direct_api: bool = True,
                 executor_provider: str = "openai",
                 executor_api_key: Optional[str] = None):
        
        self.max_iter = max_iter
        self.window = context_window
        self.num_of_samples = num_of_samples
        
        # Task Mapping
        task_map = {
            'mgsm': MGSM_Task,
            'gsmhard': GSMHARD_Task,
            'mbpp': MBPP_Task,
            'humaneval': HumanEval_Task
        }
        self.task = task_map[task_name]()
        
        # Setup Paths
        self.base_dir = "../colab_results" if IN_COLAB else "../results"
        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "systems"), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "logs"), exist_ok=True)
        
        self.messages_path = os.path.join(self.base_dir, f"{task_name}_messages.json")
        self.system_path = os.path.join(self.base_dir, "systems", f"{task_name}_archive.jsonl")
        self.log_path = os.path.join(self.base_dir, "logs", f"{task_name}_run.jsonl")

        # API Key Handling (Colab Secrets support)
        if api_key is None and IN_COLAB:
            try:
                secret_name = 'DEEPSEEK_API_KEY' if model.startswith('deepseek') else 'OPENAI_API_KEY'
                api_key = userdata.get(secret_name)
                logger.info(f"Retrieved {secret_name} from Colab Secrets")
            except:
                logger.warning(f"Could not find '{secret_name}' in Colab Secrets")

        if executor_api_key is None and IN_COLAB:
            try:
                executor_secret_name = 'DEEPSEEK_API_KEY' if executor_provider == 'deepseek' else 'OPENAI_API_KEY'
                executor_api_key = userdata.get(executor_secret_name)
                logger.info(f"Retrieved {executor_secret_name} from Colab Secrets")
            except:
                logger.warning(f"Could not find '{executor_secret_name}' in Colab Secrets")

        self.meta_agent = MetaAgent(
            model=model,
            task=self.task,
            api_key=api_key, 
            debug_max=debug_max,
            num_of_samples=num_of_samples,
            temperature=temperature,
            port=port,
            use_direct_api=use_direct_api,
            executor_provider=executor_provider,
            executor_api_key=executor_api_key,
        )

        self.messages = []
    
    def optimize_system(self):
        logger.info(f"Starting Colab Optimization for task: {self.task.__class__.__name__}")
        
        # Initial evaluation or setup
        eval_history = self.task.get_initial_history()
        best_valid_acc = 0
        best_system = ""

        for i in range(self.max_iter):
            logger.info(f"--- Iteration {i+1}/{self.max_iter} ---")
            
            # Construct prompt from history
            system_prompt, initial_prompt = self.task.get_prompt(eval_history[-self.window:])
            self.messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": initial_prompt}
            ]
            
            # Get new system from Meta-Agent
            model_output, new_system, feedback, valid_acc, test_acc = self.meta_agent.improve_system(self.messages)
            
            # Log results
            result_entry = {
                "iteration": i,
                "valid_acc": valid_acc,
                "test_acc": test_acc,
                "system": new_system
            }
            
            with open(self.log_path, "a") as f:
                f.write(json.dumps(result_entry) + "\n")
            
            if valid_acc > best_valid_acc:
                best_valid_acc = valid_acc
                best_system = new_system
                logger.info(f"New Best System! Valid Acc: {valid_acc}")

        logger.info(f"Optimization Finished. Best Valid Acc: {best_valid_acc}")
        return best_system

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='mgsm')
    parser.add_argument('--model', type=str, default='meta-llama/Meta-Llama-3-8B-Instruct')
    parser.add_argument('--iters', type=int, default=5)
    args = parser.parse_args()

    optimizer = ColabSystemOptimizer(
        task_name=args.task,
        model=args.model,
        max_iter=args.iters
    )
    optimizer.optimize_system()
