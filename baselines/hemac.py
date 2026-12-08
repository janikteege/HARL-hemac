"""potential fields implementation as a baseline for the quadcopters strategy."""

import numpy as np
from hemac.helpers.helper import game_ref_to_world_ref


def potential_fields(robot_position, goal_position, obstacles_rect):
    """Compute the velocity command for the robot using the potential fields method.

    Args.
    ----------
    robot_position : numpy.ndarray. The current position of the robot (2D vector).
    goal_position : numpy.ndarray. The goal position relative to robot (2D vector).
    obstacles_rect : list of numpy.ndarray. A list of positions of obstacles - pygame rectangles (each a 2D vector).

    Returns
    -------
    numpy.ndarray: The velocity command (2D vector).

    """
    # Potential fields parameters
    robot_radius = 20
    attractive_coefficient = 3
    repulsive_coefficient = 20.0
    repulsive_threshold = 30.0

    def closest_point_in_rect(rect, point):
        """Find the distance to the closest point in a rectangle to a given point.

        Args.
        ----------
        rect (pygame.Rect): The rectangle.
        point (tuple): The point (x, y).

        Returns
        -------
        tuple: The closest point (x, y) in the rectangle to the given point,
        or the closest point on the boundary of the rect if the point is inside it.

        """
        left = rect.left
        right = rect.right
        top = rect.top
        bottom = rect.bottom

        if rect.collidepoint(point[0], point[1]):
            # Point is inside the rectangle
            px = point[0]
            py = point[1]
            distance_left = (px - left, (left, py))
            distance_right = (right - px, (right, py))
            distance_top = (py - top, (px, top))
            distance_bottom = (bottom - py, (px, bottom))
            # Get the minimum distance and corresponding point
            min_distance, closest_point = min(
                distance_left,
                distance_right,
                distance_top,
                distance_bottom,
                key=lambda x: x[0],
            )
            to_closest_point = np.array(
                [closest_point[0] - point[0], closest_point[1] - point[1]]
            )
        else:
            closest_x = max(rect.left, min(point[0], rect.right))
            closest_y = max(rect.top, min(point[1], rect.bottom))

            to_closest_point = np.array([closest_x - point[0], closest_y - point[1]])

        return to_closest_point

    # Calculate attractive force
    def attractive_force(position, goal):
        return np.clip(
            [attractive_coefficient * goal[0], attractive_coefficient * goal[1]],
            -10,
            10,
            dtype=np.float32,
        )

    # Calculate repulsive force #TODO implement relative measurements in the environment!
    def repulsive_force(position, obstacle):
        to_closest_point = closest_point_in_rect(obstacle, position)
        distance = max(np.linalg.norm(to_closest_point) - robot_radius, 1.0)
        # print(f"distance to closest point: {distance}")
        if distance < repulsive_threshold:
            return np.array(
                repulsive_coefficient
                * (1 / distance - 1 / repulsive_threshold)
                * (to_closest_point / distance),
                dtype=np.float32,
            )
        else:
            return np.array([0.0, 0.0], dtype=np.float32)

    # Calculate total force
    force = attractive_force(robot_position, goal_position)
    # print(f"attractive force: {force}")
    for obstacle in obstacles_rect:
        force -= repulsive_force(robot_position, obstacle)

    action = np.clip(np.array(force, dtype=np.float32), -10, 10)
    return action


def continuous_drone_action(robot_position, goal_displacement, obstacles_rect):
    # use world coordinates as input then change to pygame
    vx, vy = potential_fields(
        robot_position, [goal_displacement[0], -goal_displacement[1]], obstacles_rect
    )
    # convert to proper coordinates and add recharge flag
    return np.array([vx, -vy, 0.0], dtype=np.float32)


# observer


def obstacle_patrol_waypoints(obstacle, margin, area):
    expanded = obstacle.inflate(2 * margin, 2 * margin)
    if not area.contains(expanded):
        raise ValueError("Expanded patrol route extends outside the map.")
    return [
        game_ref_to_world_ref(point, area)
        for point in (
            expanded.topleft,
            expanded.topright,
            expanded.bottomright,
            expanded.bottomleft,
        )
    ]


def observer_action(observation, desired_position, tolerance_angle):
    """
    Selects an action to get closer to a goal.
    Needs
        observation[3] - current orientation
        observation[4] - current x
        observation[5] - current y
        desired_position
        tolerance_angle in radians when to start steering

    """
    dx = desired_position[0] - observation[4]
    dy = desired_position[1] - observation[5]

    # Direction toward the waypoint in world coordinates, measured in radians.
    desired_orientation = np.arctan2(dy, dx)

    # Wrap the heading difference to [-pi, pi): positive means turn left, negative means turn right.
    error = (desired_orientation - observation[3] + np.pi) % (2 * np.pi) - np.pi

    if error < -tolerance_angle:
        # turn right
        return 0
    if error > tolerance_angle:
        # turn left
        return 1
    else:
        # go straight
        return 2
