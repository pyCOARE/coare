Utility Functions
=================

.. note::

    These are functions that are primarily used internally by the COARE algorithm.
    However, they are exposed to the user as a part of the public API for the sake of transparency and convenience.
    Note that documentation for these functions will not be as complete as the documentation for the COARE algorithm itself.


.. py:type:: pycoare.util.NumericArray
   :canonical: numpy.typing.NDArray[numpy.integer | numpy.floating]

   A NumPy :class:`~numpy.ndarray` with an integer or floating-point dtype.

.. py:type:: pycoare.util.NumericArrayLike
   :canonical: int | float | numpy.integer | numpy.floating | NumericArray | xarray.DataArray

   Any scalar, :py:type:`NumericArray`, or :class:`~xarray.DataArray` with an integer or floating-point dtype.


.. automodule:: pycoare.util
    :members:
