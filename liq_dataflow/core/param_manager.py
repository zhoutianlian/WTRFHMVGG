class Parameter:
    def __init__(self, name, default_value, value_type, description="", constraints=None):
        """
        Initialize a parameter.

        :param name: Name of the parameter.
        :param default_value: Default value of the parameter.
        :param value_type: Expected type of the parameter (e.g., int, float, str).
        :param description: Description of the parameter.
        :param constraints: Dictionary of constraints (e.g., {'min': 0, 'max': 100}).
        """
        self.name = name
        self.default_value = default_value
        self.value_type = value_type
        self.description = description
        self.constraints = constraints if constraints is not None else {}
        self._value = default_value

    @property
    def value(self):
        """Get the current value of the parameter."""
        return self._value

    @value.setter
    def value(self, new_value):
        """Set the value of the parameter, with validation."""
        self.validate(new_value)
        self._value = new_value

    def validate(self, value):
        """Validate the value against the type and constraints."""
        if not isinstance(value, self.value_type):
            raise TypeError(f"Expected {self.value_type} for {self.name}, got {type(value)}.")

        if 'min' in self.constraints and value < self.constraints['min']:
            raise ValueError(f"{self.name} must be >= {self.constraints['min']}.")

        if 'max' in self.constraints and value > self.constraints['max']:
            raise ValueError(f"{self.name} must be <= {self.constraints['max']}.")

        if 'allowed' in self.constraints and value not in self.constraints['allowed']:
            raise ValueError(f"{self.name} must be one of {self.constraints['allowed']}.")

    def __repr__(self):
        return f"Parameter(name={self.name}, value={self.value}, type={self.value_type}, description={self.description})"


class ParameterManager:
    def __init__(self):
        """Initialize a parameter manager."""
        self.parameters = {}

    def add_parameter(self, parameter):
        """Add a parameter to the manager."""
        if not isinstance(parameter, Parameter):
            raise TypeError("Expected a Parameter object.")
        self.parameters[parameter.name] = parameter

    def get_parameter(self, name):
        """Get a parameter by name."""
        if name not in self.parameters:
            raise KeyError(f"Parameter '{name}' not found.")
        return self.parameters[name]

    def set_parameter(self, name, value):
        """Set the value of a parameter by name."""
        if name not in self.parameters:
            raise KeyError(f"Parameter '{name}' not found.")
        self.parameters[name].value = value

    def validate_parameters(self):
        """Validate all parameters."""
        for param in self.parameters.values():
            param.validate(param.value)

    def to_dict(self):
        """Export parameters to a dictionary."""
        return {name: param.value for name, param in self.parameters.items()}

    def from_dict(self, param_dict):
        """Import parameters from a dictionary."""
        for name, value in param_dict.items():
            if name in self.parameters:
                self.set_parameter(name, value)
            else:
                raise KeyError(f"Parameter '{name}' not found in manager.")

    def __repr__(self):
        return f"ParameterManager(parameters={list(self.parameters.keys())})"





# Add parameters
# manager.add_parameter(Parameter(name="threshold", default_value=0.5,
#                                 value_type=float, description="Threshold value", constraints={'min': 0, 'max': 1}))
# manager.add_parameter(Parameter(name="mode", default_value="fast", value_type=str,
#                                 description="Processing mode", constraints={'allowed': ['fast', 'slow']}))


# Set parameter values
# manager.set_parameter("threshold", 0.7)
# manager.set_parameter("window_size", 15)
# manager.set_parameter("mode", "fast")

# Validate parameters
# manager.validate_parameters()

# Export parameters to a dictionary
# param_dict = manager.to_dict()

# Import parameters from a dictionary
# new_param_dict = {"threshold": 0.8, "window_size": 20, "mode": "slow"}
# manager.from_dict(new_param_dict)

# Access a specific parameter
# print("Threshold Parameter:", manager.get_parameter("threshold"))