from jax import grad, vmap
import jax.numpy as jnp
import numpy as np

x_array = np.array([1., 2., 3.])
x_array_jnp = jnp.array([1., 2., 3.])

print("Type of NumPy array:", type(x_array))
print("Type of JAX NumPy array:", type(x_array_jnp))