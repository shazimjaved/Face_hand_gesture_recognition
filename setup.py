from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="face-hand-gesture-recognition",
    version="1.0.0",
    author="Asadrammy",
    author_email="",
    description="Enhanced Unified Hand and Face Gesture Recognition System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Asadrammy/Face_hand_gesture_recognition.git",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
        ],
    },
    entry_points={
        "console_scripts": [
            "gesture-recognition=enhanced_unified_demo:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.h5", "*.json", "*.txt"],
    },
    keywords="gesture recognition, computer vision, mediapipe, tensorflow, hand gestures, face expressions, real-time, machine learning",
    project_urls={
        "Bug Reports": "https://github.com/Asadrammy/Face_hand_gesture_recognition/issues",
        "Source": "https://github.com/Asadrammy/Face_hand_gesture_recognition",
        "Documentation": "https://github.com/Asadrammy/Face_hand_gesture_recognition#readme",
    },
)
