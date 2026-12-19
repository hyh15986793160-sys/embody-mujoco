"""Gazebo + LIMO laser + slam_toolbox mapping only.

This launch deliberately does NOT start gesture_commander, fake gesture
input, gesture_bridge, or limo_base.  The only /cmd_vel source during mapping
is the teleop node started separately by the operator.

Start (gzclient stays disabled in the VM):
    ros2 launch limo_patrol_mapping mapping_sim.launch.py gui:=false rviz:=true
"""

import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.actions import RegisterEventHandler


def generate_launch_description():
    pkg = get_package_share_directory("limo_patrol_mapping")
    # Use AgileX's official four-wheel-differential LIMO description verbatim
    # (except its odom topic remap in our vendored copy).  The course plan's
    # MuJoCo model also deliberately uses four-wheel differential mode.
    urdf = os.path.join(
        get_package_share_directory("limo_description"),
        "urdf",
        "limo_four_diff.xacro",
    )
    robot_description = xacro.process_file(urdf).toxml()
    default_world = os.path.join(pkg, "worlds", "patrol_world.world")
    rviz_config = os.path.join(pkg, "rviz", "mapping.rviz")

    gui = LaunchConfiguration("gui")
    rviz = LaunchConfiguration("rviz")
    world = LaunchConfiguration("world")
    use_sim_time = LaunchConfiguration("use_sim_time")

    # 1) Publish the complete URDF (including the new Gazebo ray sensor),
    #    with simulation time.
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
    )

    # 2) Start gazebo_ros with an explicit world file.  In this VM keep gui
    #    false and inspect RViz instead.
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")
        ),
        launch_arguments={"gui": gui, "world": world, "verbose": "false"}.items(),
    )

    # 3) Spawn only after RSP has started.  spawn_entity waits for the latched
    #    robot_description and for /spawn_entity.
    spawn = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        name="spawn_limo",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-entity", "limo",
            "-x", "0.0", "-y", "0.0", "-z", "0.01",
        ],
        parameters=[{"use_sim_time": True}],
    )

    # 4) Start slam_toolbox only after spawn_entity exits successfully.
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("slam_toolbox"),
                "launch",
                "online_async_launch.py",
            )
        ),
        launch_arguments={"use_sim_time": use_sim_time}.items(),
    )

    # 5) Optional RViz view of /map and /scan.
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="limo_mapping_rviz",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(rviz),
    )

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false",
                              description="Keep false in VMware; gzclient can hang."),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="Show occupancy grid, laser and TF in RViz."),
        DeclareLaunchArgument("world", default_value=default_world,
                              description="SDF world used by gzserver."),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        rsp,
        gazebo,
        rviz_node,
        RegisterEventHandler(
            OnProcessStart(
                target_action=rsp,
                on_start=[TimerAction(period=1.5, actions=[spawn])],
            )
        ),
        RegisterEventHandler(
            OnProcessExit(
                target_action=spawn,
                on_exit=[TimerAction(period=1.5, actions=[slam])],
            )
        ),
    ])
