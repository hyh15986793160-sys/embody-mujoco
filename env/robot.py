# from xml.parsers.expat import model
import mujoco
import numpy as np


class Robot:
    def __init__(self, model, data, robot_body_name, actuator_names, max_v=1.0, max_w=1.0):
        r"""
        model: MuJoCo model, may contain multiple robots
        data: MuJoCo data, may contain multiple robots info
        robot_body_name: name of a robot body in XML (for position extraction)
        actuator_names: names of the actuators for this robot: ["actuator1", "actuator2"]
        max_v: max linear velocity v \in [-max_v, max_v]
        max_w: max angular velocity w \in [-max_w, max_w]
        """
        self.model = model
        self.data = data

        self.max_v = max_v
        self.max_w = max_w

        # get robot body id
        self.robot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, robot_body_name)
        if self.robot_id == -1:
            raise ValueError(f"[Robot] Cannot find body '{robot_body_name}' in model.")

        # joint id of the robot body
        jnt_id = self.model.body_jntadr[self.robot_id]
        self.adr = self.model.jnt_qposadr[jnt_id]

        # read actuators
        self.ctrl_idx = []
        for name in actuator_names:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) == -1:
                raise ValueError(f"[Robot] Cannot find actuator '{name}' in model.")
            self.ctrl_idx.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    def get_pos(self):
        """Return [x, y, z] world position"""
        return self.data.xpos[self.robot_id].copy()

    def get_yaw(self):
        """Return yaw angle (rotation around z)"""
        quat = self.data.xquat[self.robot_id].copy()
        w, x, y, z = quat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return yaw

    def get_state(self):
        """Return [x, y, yaw] state"""
        pos = self.get_pos()
        yaw = self.get_yaw()
        return np.array([pos[0], pos[1], yaw])

    def get_v(self):
        """
        return body's [vx, vy, vz, wx, wy, wz]
        """
        vel6 = self.data.cvel[self.robot_id].copy()
        return vel6

    def get_ctrl(self):
        return np.array([self.data.ctrl[self.ctrl_idx[0]].copy(), self.data.ctrl[self.ctrl_idx[1]].copy()])

    def set_ctrl(self, v, w):
        """
        send ctrl cmd to robot
        v: linear velocity
        w: angular velocity
        """
        self.data.ctrl[self.ctrl_idx[0]] = v
        self.data.ctrl[self.ctrl_idx[1]] = w

    def set_pos(self, xyz):
        """
        set robot position (x,y,z)
        ================================
        WARNING: mj_forward must be called after this to update the sim state
        ================================
        """
        self.data.qpos[self.adr : self.adr + 3] = np.array([xyz[0], xyz[1], xyz[2]])

    def set_yaw(self, yaw):
        """
        set robot yaw angle
        ================================
        WARNING: mj_forward must be called after this to update the sim state
        ================================
        """
        qw = np.cos(yaw / 2.0)
        qz = np.sin(yaw / 2.0)
        self.data.qpos[self.adr + 3 : self.adr + 7] = np.array([qw, 0.0, 0.0, qz])

    def set_state(self, xyz, yaw):
        """
        set robot state [x,y,yaw]
        z: height of robot
        ================================
        WARNING: mj_forward must be called after this to update the sim state
        ================================
        """
        self.set_pos(xyz)
        self.set_yaw(yaw)

    def is_collid(self):
        """
        check if the robot is in collision (if has contact)
        """
        return self.data.ncon > 0

    def continous_dyn(self):
        """
        continous dynamics of the robot
        x_dot = v * cos(theta)
        y_dot = v * sin(theta)
        theta_dot = w
        """
        state = self.get_state()
        v, w = self.get_ctrl()

        x_dot = v * np.cos(state[2])
        y_dot = v * np.sin(state[2])
        theta_dot = w

        return np.array([x_dot, y_dot, theta_dot])

    def discrete_dyn(self, state, control, dt):
        """
        discrete dynamics of the robot
        state: [x, y, theta]
        control: [v, w]
        dt: time step
        """
        x, y, theta = state
        v, w = control

        x_new = x + v * np.cos(theta) * dt
        y_new = y + v * np.sin(theta) * dt
        theta_new = theta + w * dt

        return np.array([x_new, y_new, theta_new])


class LimoRobot:
    """LIMO four-wheel differential-drive adapter for the course vehicle.

    The geometry constants come from ``limo_sim.urdf.xacro`` /
    ``limo_ackerman_base.xacro`` (not from the different LIMO Pro model).
    ``set_ctrl`` accepts a body-frame command ``(v [m/s], w [rad/s])`` and
    converts it to four wheel-speed targets.  All four wheels are driven at
    the same speed on each side.  Wheel spin about +y is positive when the
    vehicle moves in +x.

    The public methods used by the rest of the project (``set_ctrl``,
    ``get_state``, ``get_pos``, ``get_yaw``) deliberately mirror ``Robot``.
    """

    BASE_MASS = 2.1557
    WHEEL_MASS = 0.5
    WHEELBASE = 0.20
    TRACK = 0.14
    WHEEL_RADIUS = 0.045
    WHEEL_WIDTH = 0.045
    WHEEL_HALF_WIDTH = WHEEL_WIDTH / 2.0
    BASE_HEIGHT = 0.10
    BASE_SIZE = (0.13, 0.12, 0.10)
    BASE_Z = 0.145998
    WHEEL_Z = -0.100998
    MAX_WHEEL_SPEED = 30.0

    WHEEL_BODIES = (
        "front_left_wheel",
        "front_right_wheel",
        "rear_left_wheel",
        "rear_right_wheel",
    )
    WHEEL_JOINTS = (
        "front_left_joint",
        "front_right_joint",
        "rear_left_joint",
        "rear_right_joint",
    )
    WHEEL_ACTUATORS = (
        "front_left_motor",
        "front_right_motor",
        "rear_left_motor",
        "rear_right_motor",
    )
    # Contribution of +w to wheel surface speed: -w*y_wheel.  Left wheels
    # (y > 0) slow down for a positive (counter-clockwise/left) turn.
    WHEEL_TURN_SIGNS = (-1, 1, -1, 1)

    def __init__(
        self,
        model,
        data,
        robot_body_name="base_link",
        wheel_joint_names=WHEEL_JOINTS,
        wheel_actuator_names=WHEEL_ACTUATORS,
        max_v=1.0,
        max_w=1.5,
        wheel_radius=WHEEL_RADIUS,
        track=TRACK,
    ):
        self.model = model
        self.data = data
        self.max_v = float(max_v)
        self.max_w = float(max_w)
        self.wheel_radius = float(wheel_radius)
        self.track = float(track)

        self.robot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_body_name)
        if self.robot_id < 0:
            raise ValueError(f"[LimoRobot] Cannot find body '{robot_body_name}'.")
        self.jnt_id = model.body_jntadr[self.robot_id]
        if self.jnt_id < 0 or model.jnt_type[self.jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("[LimoRobot] base_link must have a free joint.")
        self.adr = int(model.jnt_qposadr[self.jnt_id])

        self.joint_ids = []
        self.joint_dofadrs = []
        for name in wheel_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"[LimoRobot] Cannot find wheel hinge '{name}'.")
            self.joint_ids.append(jid)
            self.joint_dofadrs.append(int(model.jnt_dofadr[jid]))

        self.ctrl_idx = []
        for name in wheel_actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise ValueError(f"[LimoRobot] Cannot find actuator '{name}'.")
            self.ctrl_idx.append(aid)

        self.robot_geom_ids = {
            gid
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) == self.robot_id
            or int(model.body_parentid[int(model.geom_bodyid[gid])]) == self.robot_id
        }

    def get_pos(self):
        """Return ``[x, y, z]`` read from the free joint's generalized position."""
        return self.data.qpos[self.adr : self.adr + 3].copy()

    def get_yaw(self):
        """Return planar heading (wrapped to ``[-pi, pi)``) from quaternion qpos."""
        w, x, y, z = self.data.qpos[self.adr + 3 : self.adr + 7]
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return float(np.arctan2(siny_cosp, cosy_cosp))

    def get_state(self):
        """Return the planar state ``[x, y, yaw]``."""
        pos = self.get_pos()
        return np.array([pos[0], pos[1], self.get_yaw()], dtype=float)

    def get_wheel_speeds(self):
        """Measured wheel angular velocities [rad/s], in ``WHEEL_JOINTS`` order."""
        return np.array([self.data.qvel[i] for i in self.joint_dofadrs], dtype=float)

    def get_wheel_speed_targets(self):
        """Last velocity-actuator targets [rad/s], in ``WHEEL_ACTUATORS`` order."""
        return np.asarray(self.data.ctrl[self.ctrl_idx], dtype=float).copy()

    def set_ctrl(self, v, w):
        """Apply a body-frame twist command through the four wheel servos.

        ``v`` is clipped to ``[-max_v, max_v]`` and ``w`` to
        ``[-max_w, max_w]``.  Positive ``w`` turns left (counter-clockwise).
        """
        if not (np.isfinite(v) and np.isfinite(w)):
            raise ValueError("[LimoRobot] v and w must be finite.")
        v = float(np.clip(v, -self.max_v, self.max_v))
        w = float(np.clip(w, -self.max_w, self.max_w))
        half_track_speed = 0.5 * w * self.track
        targets = []
        for turn_sign in self.WHEEL_TURN_SIGNS:
            wheel_linear = v + turn_sign * half_track_speed
            targets.append(
                float(
                    np.clip(
                        wheel_linear / self.wheel_radius,
                        -self.MAX_WHEEL_SPEED,
                        self.MAX_WHEEL_SPEED,
                    )
                )
            )
        self.data.ctrl[self.ctrl_idx] = targets
        return np.asarray(targets, dtype=float)

    def is_collid(self):
        """True if a robot geom touches a map obstacle/boundary named ``ob_*``."""
        for i in range(int(self.data.ncon)):
            g1 = int(self.data.contact[i].geom1)
            g2 = int(self.data.contact[i].geom2)
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""
            robot_obstacle = (n1.startswith("ob_") and g2 in self.robot_geom_ids) or (
                n2.startswith("ob_") and g1 in self.robot_geom_ids
            )
            if robot_obstacle:
                return True
        return False
