Usage
=====

Inputs
------

.. tip::
    Both the COARE v3.5 and COARE v3.6 algorithms use the same input variables and provide the same output variables.
    This example shows how to use the COARE v3.5 algorithm, but the same steps can be used for the COARE v3.6 algorithm -
    simply replace ``coare_35`` with ``coare_36`` in any code!

This package is designed around an object oriented approach, since the number of parameters that the COARE algorithm outputs can be quite unwieldy otherwise.

Therefore, the first step in using the COARE algorithm is to create an instance of the ``coare_35`` class:

    >>> import numpy as np
    >>> from pycoare import coare_35  # import the coare_35 class
    >>> c = coare_35(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]))  # create instance of coare_35 class

Note that this (and other examples in this documentation) uses *only* wind speed as input.
This is bad practice, and ideally you should use as many input variables as possible.
See :class:`~pycoare.coare_35` or :class:`~pycoare.coare_36` for a complete list of input variables.

.. note::

    ``coare_35`` and ``coare_36`` can accept scalars (float and int), NumPy arrays, and Xarray DataArrays as input. Other data types (lists, tuples, etc.) should be converted to one of these three valid types before being passed to the COARE algorithm. All outputs will be returned as Xarray DataArrays.

Once the ``coare_35`` object is created, **the algorithm will automatically be ran**. This package currently loads all input variables into memory, so caution should be taken when using large, chunked datasets as inputs. In such cases, consider wrapping the COARE algorithm using, e.g., `xr.apply_ufunc <https://docs.xarray.dev/en/stable/generated/xarray.apply_ufunc.html>`_.

Outputs
-------

The output of the algorithm is stored in several "output classes", which can be accessed as attributes from the ``coare_35`` class.
Output classes contain "subattributes" that store the output of the algorithm, neatly divided into categories. For example, the ``fluxes`` output class contains the output of the algorithm related to air-sea fluxes.

To access the wind stress (i.e. the air-sea momentum flux), you can use the ``tau`` subattribute of the ``fluxes`` attribute of the ``coare_35`` object:

    >>> import numpy as np
    >>> from pycoare import coare_35
    >>> c = coare_35(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]))  # create instance of coare_35 class
    >>> c.fluxes.tau  # access the wind stress
    <xarray.DataArray (dim_0: 6)> Size: 48B
    array([0.        , 0.00060093, 0.00165957, 0.00319516, 0.00520412, 0.00768739])
    Dimensions without coordinates: dim_0
    Attributes:
        long_name:      Wind Stress Magnitude
        standard_name:  magnitude_of_surface_downward_stress
        units:          N m^-2

All outputs are returned as Xarray DataArrays, which contain metadata such as units. To convert the output to a NumPy array, you can use the ``.data`` attribute of the Xarray DataArray:

    >>> c.fluxes.tau.data  # convert to NumPy array
    array([0.        , 0.00060093, 0.00165957, 0.00319516, 0.00520412, 0.00768739])


.. important::

    These "output classes" (coare_35.fluxes, coare_35.transfer_coefficients, etc.) should only ever be accessed from within a ``coare_35`` or ``coare_36`` instance (as shown here and in the examples).

As another example, the ``transfer_coefficients`` output class contains the output of the algorithm related, unsurprisingly, to transfer coefficients.
To access the neutral wind stress transfer coefficient (i.e., neutral drag coefficient), you can use the ``cdn_rf`` subattribute of the ``transfer_coffiencient`` attribute of the ``coare_35`` object:

    >>> import numpy as np
    >>> from pycoare import coare_35
    >>> c = coare_35(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]))  # create instance of coare_35 class
    >>> c.transfer_coefficients.cdn_rf  # access the drag coefficient
    <xarray.DataArray (dim_0: 6)> Size: 48B
    array([0.00123601, 0.00112526, 0.00104171, 0.0009886 , 0.00095128, 0.00092439])
    Dimensions without coordinates: dim_0
    Attributes:
        long_name:      Neutral Wind Stress Transfer Coefficient at Reference Hei...
        standard_name:  surface_drag_coefficient_in_air
        units:          1

Available Output Classes
------------------------

The available output classes accessible from a :class:`~pycoare.coare_35` instance are:

* :class:`~pycoare.coare_35.fluxes`
* :class:`~pycoare.coare_35.transfer_coefficients`
* :class:`~pycoare.coare_35.stability_functions`
* :class:`~pycoare.coare_35.velocities`
* :class:`~pycoare.coare_35.temperatures`
* :class:`~pycoare.coare_35.humidities`

The same output classes are available from a :class:`~pycoare.coare_36` instance:

* :class:`~pycoare.coare_36.fluxes`
* :class:`~pycoare.coare_36.transfer_coefficients`
* :class:`~pycoare.coare_36.stability_functions`
* :class:`~pycoare.coare_36.velocities`
* :class:`~pycoare.coare_36.temperatures`
* :class:`~pycoare.coare_36.humidities`

The links above will take you to the documentation for each of these output classes.
This contains information on the subattributes that are available in each output class.
