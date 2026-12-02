from setuptools import setup

setup(
    name="battery-bms-audit",
    version="1.0.0",
    description="Battery management system data audit module",
    py_modules=["bms_audit"],
    package_dir={"": "codes"},
    install_requires=["pandas", "numpy"]
)
