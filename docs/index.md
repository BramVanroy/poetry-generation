# Poetry generation *without prompting for it*

Generating rhyming poetry with language models. The model never gets an instruction to write a poem. It continues a prompt as ordinary text, and the code controls the generation so that the text follows a rhyme scheme and a number of syllables per line. See [How it works](how-it-works.md) for the details.

## Example

--8<-- "README.md:example"

## Installation

--8<-- "README.md:installation"

## Development

| Command | What it does |
| --- | --- |
| `make test` | Run tests and doctests with coverage |
| `make quality` | Lint and format checks (no changes) |
| `make style` | Auto-fix lint issues and reformat |
| `make docs` | Live preview of the documentation |

The version number comes from git tags such as `v1.2.3`.

## Credits

The default topic model was trained on [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-By 1.0). The idea of steering poems with an NMF topic model comes from [Automatic Poetry Generation from Prosaic Text](https://aclanthology.org/2020.acl-main.223/) by Tim Van de Cruys (ACL 2020).
