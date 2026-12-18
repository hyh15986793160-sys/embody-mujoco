from glob import glob

from setuptools import setup

package_name = "limo_patrol_mapping"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/urdf", glob("urdf/*")),
        ("share/" + package_name + "/worlds", glob("worlds/*.world")),
        ("share/" + package_name + "/rviz", glob("rviz/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="wpc",
    maintainer_email="wpc@example.com",
    description="Gazebo mapping-only simulation for the course LIMO patrol project",
    license="MIT",
    entry_points={
        "console_scripts": [
            "auto_mapper = limo_patrol_mapping.auto_mapper:main",
        ],
    },
)
