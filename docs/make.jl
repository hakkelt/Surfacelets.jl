using Documenter, DocumenterInterLinks, Surfacelets
using Documenter: Remotes

DocMeta.setdocmeta!(Surfacelets, :DocTestSetup, :(using Surfacelets, Random); recursive = true)

# Links into the manuals of the two dependencies (`@extref`).
links = InterLinks(
    "AbstractMultiscaleTransforms" => "https://hakkelt.github.io/AbstractMultiscaleTransforms.jl/stable/",
    "MultiscaleFilterBanks" => "https://hakkelt.github.io/MultiscaleFilterBanks.jl/stable/",
)

makedocs(;
    modules = [Surfacelets],
    sitename = "Surfacelets.jl",
    # The repository has no `origin` remote in a fresh local clone, and
    # Documenter derives source links from it, so name it explicitly.
    repo = Remotes.GitHub("hakkelt", "Surfacelets.jl"),
    plugins = [links],
    authors = "Tamás Hakkel",
    format = Documenter.HTML(;
        canonical = "https://hakkelt.github.io/Surfacelets.jl",
    ),
    pages = [
        "Home" => "index.md",
        "How-to guides" => [
            "Use the transforms" => "guide/transforms.md",
        ],
        "Explanation" => [
            "Theory" => "theory.md",
            "Properties of the transforms" => "properties.md",
        ],
        "Reference" => [
            "API" => "api.md",
        ],
    ],
    checkdocs = :public,
)

deploydocs(;
    repo = "github.com/hakkelt/Surfacelets.jl",
    devbranch = "master",
)
