"""Small curated study-order suggestions using existing canonical skill names.

These are planning assumptions, NOT official course prerequisites or universal
requirements. For example, Spark also has non-Python APIs. Callers can replace
this entire mapping with verified/domain-specific dependencies, or use {} to
disable the suggestions. Statistical association rules never add edges here.
"""

from types import MappingProxyType


SUGGESTED_PREREQUISITES = MappingProxyType({
    "Apache Airflow": ("Python",),
    "Apache Spark": ("Python", "SQL"),
    "Deep Learning": ("Machine Learning",),
    "Kubernetes": ("Docker",),
    "PyTorch": ("Python", "Deep Learning"),
    "React": ("JavaScript",),
    "TensorFlow": ("Python", "Deep Learning"),
})
