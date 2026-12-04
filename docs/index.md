# Poetry Generation

Generating rhyming poetry with language models. The model never gets an instruction to write a poem. It continues a prompt as ordinary text, and the code controls the generation so that the text follows a rhyme scheme and a number of syllables per line. See [How it works](how-it-works.md) for the details.

## Example

A poem from `run_poet.py` with the prompt "An old, silent", no topic, the line lengths 11-6-8-11-6-8 and the rhyme scheme A-B-A-B-C-B (32 candidates per line):

```text
An old, silent man was standing at attention.
He waved his hand in front
of him and began to mention
details he hadn't heard before – the hunt
that had taken place
two hundred years ago with such blunt
```

The lines rhyme as the scheme asks: "attention" rhymes with "mention", and "front" with "hunt" and "blunt". The poems are not always this good: forced rhyme words can sound odd.

## Installation

--8<-- "README.md:installation"

## Development

--8<-- "README.md:development"

## Credits

The default topic model comes from the poetry generation system of Tim Van de Cruys ([timvdc/poetry](https://github.com/timvdc/poetry)), described in [Automatic Poetry Generation from Prosaic Text](https://aclanthology.org/2020.acl-main.223/) (ACL 2020).
