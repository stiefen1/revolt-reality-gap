import gymnasium as gym
import numpy as np
import numpy.typing as npt
from typing import Any, Dict, Optional, Protocol, Tuple

from src.rl.rarl.dynamics import TrajTrackingDynamics


class OpponentPolicy(Protocol):
    """Prediction interface shared by learned policies and test opponents."""

    def predict(
        self, observation: npt.NDArray, deterministic: bool = False
    ) -> Tuple[npt.NDArray, Any]:
        ...


class ProtagonistEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(
        self, 
        dynamics: TrajTrackingDynamics,
        adversary: Optional[OpponentPolicy] = None,
        adversary_prob: float = 1.0,
    ) -> None:
        super().__init__()
        
        self.dynamics = dynamics
        self.adversary = adversary
        
        # Probability that the adversary acts in an episode, drawn at every reset
        # (1.0 = plain RARL). The policy is not told whether it is active.
        self.adversary_prob = adversary_prob
        self.adversary_active = True
        
        self.action_space = dynamics.action_space
        self.observation_space = dynamics.observation_space
        self.render_mode = dynamics.render_mode
        
        self.observation = None
        
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2**31 - 1))
        
        self.adversary_active = bool(self.np_random.random() < self.adversary_prob)
        
        observation, info = self.dynamics.reset(
            seed=seed, 
            options=options,
        )
        
        self.observation = observation
        return observation, info
    
    def step(self, protagonist_action: npt.NDArray) -> Tuple[Dict, float, bool, bool, Dict]:
        if self.adversary is None or not self.adversary_active:
            adversary_action = np.zeros(3, dtype=np.float32)
        else:
            flat_observation = gym.spaces.flatten(self.observation_space, self.observation)
            adversary_action, _ = self.adversary.predict(flat_observation, deterministic=False)
        
        observation, reward, terminated, truncated, info = self.dynamics.step(
            protagonist_action=protagonist_action,
            adversary_action=adversary_action,
        )
        
        if terminated or truncated:
            self.observation = None
        else:
            self.observation = observation
        
        return observation, reward, terminated, truncated, info
    
    def render(self) -> None:
        self.dynamics.render()

    def close(self) -> None:
        self.dynamics.close()
        
   
class AdversaryEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(
        self, 
        dynamics: TrajTrackingDynamics,
        protagonist: Optional[OpponentPolicy] = None,
    ) -> None:
        super().__init__()
        
        self.dynamics = dynamics
        self.protagonist = protagonist
        
        self.action_space = gym.spaces.Box(
            low=-1.0, 
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        
        self.observation_space = dynamics.observation_space
        self.render_mode = dynamics.render_mode
        
        self.observation = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2**31 - 1))
        
        observation, info = self.dynamics.reset(
            seed=seed, 
            options=options,
        )
        
        self.observation = observation
        return observation, info
    
    def step(self, adversary_action: npt.NDArray) -> Tuple[Dict, float, bool, bool, Dict]:
        if self.protagonist is None:
            raise RuntimeError("Set a protagonist policy before stepping")
        
        flat_observation = gym.spaces.flatten(self.observation_space, self.observation)
        protagonist_action, _ = self.protagonist.predict(flat_observation, deterministic=False)
        observation, reward, terminated, truncated, info = self.dynamics.step(
            protagonist_action=protagonist_action,
            adversary_action=adversary_action,
        )
        
        if terminated or truncated:
            self.observation = None
        else:
            self.observation = observation
        
        return observation, -reward, terminated, truncated, info
    
    def render(self) -> None:
        self.dynamics.render()

    def close(self) -> None:
        self.dynamics.close()
        

def check_environment() -> None:
    import matplotlib.pyplot as plt
    from stable_baselines3.common.env_checker import check_env
    from src.rl.configs import TrainCfg

    class ZeroPolicy:
        def __init__(self, action_shape: Tuple[int, ...]) -> None:
            self.action = np.zeros(action_shape, dtype=np.float32)

        def predict(self, observation: npt.NDArray, deterministic: bool = False) -> Tuple[npt.NDArray, None]:
            return self.action.copy(), None

    cfg = TrainCfg.from_yaml("configs/rarl/train_ppo_local.yaml")

    protagonist_dynamics = TrajTrackingDynamics(
        cfg=cfg.env,
        force_limits=(1.0, 1.0, 1.0),  # Example test limits.
        render_mode="human",
    )
    adversary_dynamics = TrajTrackingDynamics(
        cfg=cfg.env,
        force_limits=(1.0, 1.0, 1.0),
        render_mode="human",
    )

    protagonist_env = ProtagonistEnv(
        dynamics=protagonist_dynamics,
        adversary=ZeroPolicy((3,)),
    )
    adversary_env = AdversaryEnv(
        dynamics=adversary_dynamics,
        protagonist=ZeroPolicy(protagonist_dynamics.action_space.shape)
    )
    
    for name, env in (
        ("Protagonist", protagonist_env),
        ("Adversary", adversary_env),
    ):
        # Let failures stop the test so they can be fixed.
        check_env(env)
        print(f"{name} environment passes all checks!")

        obs, info = env.reset(seed=42)

        for step in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()

            print(
                f"{name}, step {step}: "
                f"reward={reward:.3f}, "
                f"distance={env.dynamics.dist_to_target():.1f} m"
            )

            if terminated or truncated:
                env.reset()

    plt.show(block=True)


if __name__ == "__main__":
    check_environment()
    
    
    
