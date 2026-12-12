defmodule ImageVision.Options do
  @moduledoc false

  # Checks the options and values a caller passes to the task modules,
  # so that a bad one is an `{:error, %Image.Error{}}` and never a raise
  # further down.

  # Far beyond any image, and small enough that arithmetic on a size or
  # a coordinate cannot overflow a float.
  @limit 1.0e9

  @type kind ::
          :unit_interval
          | :size
          | :batch_size
          | :string
          | :string_or_nil
          | :colour
          | :colours
          | :repository
          | :keyword
          | :server_name

  @doc false
  defguard is_unit_interval(value) when is_number(value) and value >= 0 and value <= 1

  @doc false
  defguard is_coordinate(value)
           when is_number(value) and value >= -@limit and value <= @limit

  @doc false
  defguard is_size(value) when is_number(value) and value >= 0 and value <= @limit

  # Checks that `options` is a keyword list and that each option named
  # in `kinds`, where given, has a value of its kind. Other options are
  # left alone.
  @doc false
  @spec validate(term(), atom(), [{atom(), kind()}]) :: :ok | {:error, Image.Error.t()}
  def validate(options, operation, kinds) do
    if Keyword.keyword?(options) do
      validate_each(kinds, options, operation)
    else
      ImageVision.Errors.invalid_argument(options, operation, "a keyword list of options")
    end
  end

  defp validate_each([], _options, _operation) do
    :ok
  end

  defp validate_each([{key, kind} | rest], options, operation) do
    value = Keyword.get(options, key)

    if not Keyword.has_key?(options, key) or valid?(kind, value) do
      validate_each(rest, options, operation)
    else
      expected = "#{describe(kind)} for #{inspect(key)}"
      ImageVision.Errors.invalid_argument(value, operation, expected)
    end
  end

  # True for a proper list whose every element passes `fun`.
  @doc false
  @spec list_of?(term(), (term() -> boolean())) :: boolean()
  def list_of?([], _fun) do
    true
  end

  def list_of?([element | rest], fun) do
    fun.(element) and list_of?(rest, fun)
  end

  def list_of?(_other, _fun) do
    false
  end

  # True for text that can name a file or go to a tokenizer.
  @doc false
  @spec text?(term()) :: boolean()
  def text?(value) do
    is_binary(value) and String.valid?(value) and not String.contains?(value, <<0>>)
  end

  defp valid?(:unit_interval, value) do
    is_unit_interval(value)
  end

  defp valid?(:size, value) do
    is_size(value)
  end

  defp valid?(:batch_size, value) do
    is_integer(value) and value > 0
  end

  defp valid?(:string, value) do
    value != "" and text?(value)
  end

  defp valid?(:string_or_nil, value) do
    is_nil(value) or text?(value)
  end

  # A colour goes into an SVG attribute, so only the characters CSS
  # colours are written with are allowed. An atom such as `:red` is a
  # colour name.
  defp valid?(:colour, value) when is_binary(value) do
    String.match?(value, ~r/\A[a-zA-Z0-9#(),.%\/ +-]+\z/)
  end

  defp valid?(:colour, value) do
    is_atom(value) and not is_nil(value) and valid?(:colour, Atom.to_string(value))
  end

  defp valid?(:colours, value) do
    match?([_ | _], value) and list_of?(value, &valid?(:colour, &1))
  end

  # The forms `Bumblebee.load_model/2` takes.
  defp valid?(:repository, {:hf, repository}) do
    valid?(:string, repository)
  end

  defp valid?(:repository, {:hf, repository, options}) do
    valid?(:string, repository) and Keyword.keyword?(options)
  end

  defp valid?(:repository, {:local, directory}) do
    valid?(:string, directory)
  end

  defp valid?(:repository, _value) do
    false
  end

  defp valid?(:keyword, value) do
    Keyword.keyword?(value)
  end

  defp valid?(:server_name, value) do
    is_atom(value) and not is_nil(value)
  end

  defp describe(:unit_interval) do
    "a number in [0.0, 1.0]"
  end

  defp describe(:size) do
    "a non-negative number"
  end

  defp describe(:batch_size) do
    "a positive integer"
  end

  defp describe(:string) do
    "a non-empty string"
  end

  defp describe(:string_or_nil) do
    "a string or nil"
  end

  defp describe(:colour) do
    "a CSS colour string"
  end

  defp describe(:colours) do
    "a non-empty list of CSS colour strings"
  end

  defp describe(:repository) do
    "{:hf, repository}, {:hf, repository, options} or {:local, directory}"
  end

  defp describe(:keyword) do
    "a keyword list"
  end

  defp describe(:server_name) do
    "an atom"
  end
end
