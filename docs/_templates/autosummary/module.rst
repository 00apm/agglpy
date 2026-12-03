{# One page per public module. Its members are the names in __all__
   (autosummary_ignore_module_all = False), so a new public name gets
   its page without editing a list. #}
{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
   :no-members:

{% if classes %}
.. rubric:: Classes

.. autosummary::
   :toctree:
{% for item in classes %}
   {{ item }}
{%- endfor %}
{% endif %}
{% if functions %}
.. rubric:: Functions

.. autosummary::
   :toctree:
{% for item in functions %}
   {{ item }}
{%- endfor %}
{% endif %}
{# autosummary lists only the constants defined in the module itself;
   the rest of __all__ (core.SEGMENT_TYPES comes from a private module)
   goes here. #}
{% set constants = members | reject("in", classes + functions + exceptions) | list %}
{% if constants %}
.. rubric:: Constants

.. autosummary::
   :toctree:
{% for item in constants %}
   {{ item }}
{%- endfor %}
{% endif %}
{% if exceptions %}
.. rubric:: Errors and warnings

.. autosummary::
   :toctree:
{% for item in exceptions %}
   {{ item }}
{%- endfor %}
{% endif %}
