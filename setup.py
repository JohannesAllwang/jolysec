from setuptools import find_packages, setup

setup(
    name='jolysec',
    packages=find_packages(),
    # package_dir = {'':'jolib'},
    version='0.0.1',
    description='Library to assist the handling of experimental SEC-SWAXS data',
    author='Johannes Allwang',
    include_package_data=True,
    license='GPL3.0',
    package_dir={ "": "src" },
    package_data={
        # Include the script in the package
        "": ["scripts/smooth-saxs-curve.sh"],
    },
)
