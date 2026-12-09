import argparse
import json
from datetime import datetime
from pathlib import Path

import gymnasium
import numpy as np
import torch
from hemac import HeMAC_v0
from hemac.environment.drone import Drone
from hemac.environment.HeMAC import HeMAC
from hemac.environment.observer import Observer
from hemac.environment.provisioner import Provisioner
from hemac.helpers.helper import game_ref_to_world_ref
from tqdm import tqdm

from baselines.hemac import (
    continuous_drone_action,
    observer_action,
    obstacle_patrol_waypoints,
)
from harl.models.policy_models.stochastic_policy import StochasticPolicy


def main():
    # TODO: extract other chunks to functions
    # TODO: simplify config stuff
    parser, args = parse_args()

    model_dir = None
    if args["result_dir"]:
        path = Path(args["result_dir"])
        absolute = path.resolve()

        if not absolute.is_dir():
            parser.error("Path has to be a directory.")
        config_file = absolute / "config.json"
        if not config_file.is_file():
            parser.error("directory has to contain a config.json file.")
        args["load_config"] = config_file
        models = list((absolute / "models").glob("actor_agent*.pt"))
        models = list(filter(lambda model: model.is_file(), models))
        if len(models) <= 0:
            parser.error(
                "directory has to contain a subdirectory with actor_agent*.pt files."
            )
        model_dir = absolute / "models"

    if args["load_config"]:  # load config from existing config file
        with open(args["load_config"], encoding="utf-8") as file:
            all_config = json.load(file)
        args["env"] = all_config["main_args"]["env"]
        env_args: dict = all_config["env_args"]
    else:  # load config from corresponding yaml file
        parser.error("please provide a config file (json).")

    # override some stuff
    env_args.pop("state_type", None)

    if not args["result_dir"]:
        if args["action_mode"] == "discrete":
            env_args["drone_config"]["discrete_action_space"] = True
        else:
            env_args["drone_config"]["discrete_action_space"] = False

    output_path = Path(args["output_dir"])
    output_path = output_path.resolve()
    if not output_path.is_dir():
        parser.error("Output Dir has to be a directory.")

    render_mode = "human" if args["render"] else None
    env = HeMAC_v0.parallel_env(render_mode=render_mode, **env_args)
    action_mode = (
        "discrete"
        if env_args["drone_config"]["discrete_action_space"]
        else "continuous"
    )

    try:
        results = []
        actors = None
        if model_dir:
            actors = load_trained_actors(env, all_config, model_dir)
        for seed in tqdm(args["seeds"]):
            results.append(evaluate_episode(env, seed, actors, action_mode))
        save_report(output_path, results, env_args, args, all_config)
    finally:
        env.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--load_config",
        type=str,
        help="If set, load existing experiment config file (for heuristic).",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        help="Select the path of a trained model, if omitted a simple heuristic will be used. Config is used from there",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="List of seeds", required=True
    )
    parser.add_argument(
        "--action_mode",
        choices=["discrete", "continuous"],
        type=str,
        default="discrete",
        help="Whether to use continuous or discrete actions.",
    )
    parser.add_argument(
        "--render", action="store_true", help="Whether to render why evaluating."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Where output file will be saved to.",
        required=True,
    )

    # convert parsed args to dict with vars()
    return parser, vars(parser.parse_args())


def evaluate_episode(env, seed, actors, action_mode):
    observations, infos = env.reset(seed=int(seed))
    obs_dim = max(
        env.observation_space(agent).shape[0] for agent in env.possible_agents
    )
    rnn_states = None
    if actors:
        rnn_states = {
            agent: np.zeros(
                (1, policy.recurrent_n, policy.hidden_sizes[-1]),
                dtype=np.float32,
            )
            for agent, policy in actors.items()
        }
    episode_reward = 0.0

    patrols = None
    if not actors:
        # heuristic mode
        patrols = {}
        simulation: HeMAC = env.unwrapped.env
        for agent in env.possible_agents:
            agent_obj = simulation.agents_list[simulation.agent_name_mapping[agent]]
            if isinstance(agent_obj, Observer):
                # create a patrol route
                margin = 20
                if simulation.world.obstacles:
                    nearest_obstacle = min(
                        simulation.world.obstacles,
                        key=lambda obstacle: np.linalg.norm(
                            np.asarray(obstacle.center)
                            - np.asarray(agent_obj.rect.center)
                        ),
                    )
                    fits = simulation.world.area.contains(
                        nearest_obstacle.inflate(2 * margin, 2 * margin)
                    )
                    if fits:
                        waypoints = obstacle_patrol_waypoints(
                            nearest_obstacle, margin, simulation.world.area
                        )
                    else:
                        inset = simulation.world.area.inflate(
                            -10 * margin, -10 * margin
                        )
                        waypoints = [
                            game_ref_to_world_ref(point, simulation.world.area)
                            for point in (
                                inset.topleft,
                                inset.topright,
                                inset.bottomright,
                                inset.bottomleft,
                            )
                        ]
                else:
                    inset = simulation.world.area.inflate(-10 * margin, -10 * margin)
                    waypoints = [
                        game_ref_to_world_ref(point, simulation.world.area)
                        for point in (
                            inset.topleft,
                            inset.topright,
                            inset.bottomright,
                            inset.bottomleft,
                        )
                    ]
                patrols[agent] = {"waypoints": waypoints, "index": 0}

    while env.agents:
        if actors:
            actions = trained_actions(observations, obs_dim, env, actors, rnn_states)
        else:
            actions = heuristic_actions(observations, env, action_mode, patrols)
        observations, rewards, terminations, truncations, infos = env.step(actions)
        episode_reward += sum(rewards.values()) / len(rewards)
    episode_info = infos[env.possible_agents[0]]["hemac_episode"]
    result = {
        "seed": seed,
        "action_mode": action_mode,
        "episode_reward": episode_reward,
        **episode_info,
    }

    return result


def save_report(output_path, results, env_args, args, all_config):
    report = {}
    report["summary"] = summarize_results(
        results, max_cycles=int(env_args["max_cycles"])
    )
    report["seeds"] = args["seeds"]
    report["controller"] = "trained" if args["result_dir"] else "heuristic"
    report["algo"] = all_config["main_args"]["algo"] if args["result_dir"] else None
    report["checkpoint"] = args["result_dir"] if args["result_dir"] else None
    report["results"] = results
    report["env_args"] = env_args

    result_file = (
        output_path
        / f"{report['algo'] or 'heuristic'}_{results[0]['action_mode']}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    )
    with open(result_file, "x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(report["summary"])
    print(f"Saved Report to: {result_file}")


def summarize_results(results, max_cycles):
    keys = ["episode_reward", "targets_reached", "targets_delivered", "episode_length"]
    summary = {key: sum(row[key] for row in results) / len(results) for key in keys}
    summary["target_episode_rate"] = sum(
        row["episode_had_target"] for row in results
    ) / len(results)
    summary["collision_rate"] = sum(
        row["collision_termination"] for row in results
    ) / len(results)

    steps = [
        row["first_target_reached_step"]
        for row in results
        if row["first_target_reached_step"] is not None
    ]
    summary["time_to_first_target_success"] = sum(steps) / len(steps) if steps else None

    summary["time_to_first_target_capped"] = sum(
        row["first_target_reached_step"]
        if row["first_target_reached_step"] is not None
        else max_cycles
        for row in results
    ) / len(results)

    # rename to match training metrics
    summary["targets_reached_per_episode"] = summary["targets_reached"]
    summary["targets_delivered_per_episode"] = summary["targets_delivered"]
    summary.pop("targets_reached")
    summary.pop("targets_delivered")

    return summary


def heuristic_actions(observations, env, action_mode: str, patrols):
    actions = {}
    for agent in env.agents:
        simulation = env.unwrapped.env
        agent_obj = simulation.agents_list[simulation.agent_name_mapping[agent]]
        if isinstance(agent_obj, Drone):
            if action_mode == "discrete":
                continuous_action = continuous_drone_action(
                    agent_obj.rect.center,
                    observations[agent][:2],
                    simulation.world.obstacles,
                )
                action = continuous_to_discrete_action(agent_obj, continuous_action)

            else:
                action = continuous_drone_action(
                    agent_obj.rect.center,
                    observations[agent][:2],
                    simulation.world.obstacles,
                )
        elif isinstance(agent_obj, Observer):
            if patrols:
                patrol = patrols[agent]
                distance = np.linalg.norm(
                    np.asarray(patrol["waypoints"][patrol["index"]])
                    - observations[agent][4:6]
                )
                if distance < 20:
                    patrol["index"] = (patrol["index"] + 1) % len(patrol["waypoints"])
                action = observer_action(
                    observations[agent],
                    patrol["waypoints"][patrol["index"]],
                    np.pi / 16,  # ~11 degrees
                )
            else:
                action = 1
        elif isinstance(agent_obj, Provisioner):
            # TODO: change to be random
            action = 0
        else:
            raise NotImplementedError("Not an expected agent type.")
        actions[agent] = action
    return actions


@torch.no_grad
def trained_actions(
    observations, obs_dim, env, actors: dict[str, StochasticPolicy], rnn_states
):
    actions = {}
    for agent in env.agents:
        obs = np.asarray(observations[agent], dtype=np.float32)
        obs = np.pad(obs, (0, obs_dim - len(obs)))[None, :]

        action, _, next_state = actors[agent](
            obs,
            rnn_states[agent],
            np.ones((1, 1), dtype=np.float32),
            deterministic=True,
        )
        # NOTE: only works for discrete actions !!
        actions[agent] = int(action.item())
        rnn_states[agent] = next_state.cpu().numpy()
    return actions


def continuous_to_discrete_action(drone_obj, continuous_action):
    # charging
    if continuous_action[2] > 0:
        return 0
    # choose the most similar discrete movement
    return min(
        range(1, drone_obj.action_space.n),
        # compare squared distance of all discrete movements with desired movement
        key=lambda discrete_action: np.sum(
            (
                np.asarray(drone_obj.discrete_to_continuous(discrete_action)[:2])
                - continuous_action[:2]
            )
            ** 2
        ),
    )


def load_trained_actors(env, config, model_dir) -> dict[str, StochasticPolicy]:
    algo_args = config["algo_args"]
    policy_args = {**algo_args["model"], **algo_args["algo"]}
    obs_dim = max(
        env.observation_space(agent).shape[0] for agent in env.possible_agents
    )
    padded_obs_space = gymnasium.spaces.Box(
        low=-10000.0, high=10000.0, shape=(obs_dim,), dtype=np.float32
    )
    actors = {}
    for agent_id, agent in enumerate(env.possible_agents):
        policy = StochasticPolicy(
            policy_args, padded_obs_space, env.action_space(agent)
        )
        policy.load_state_dict(
            torch.load(
                Path(model_dir) / f"actor_agent{agent_id}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        policy.eval()
        actors[agent] = policy
    return actors


if __name__ == "__main__":
    main()
