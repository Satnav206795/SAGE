import torch.nn as nn

class LLM(nn.Module):
    def __init__(self, *modules):
        super().__init__()

        self.layers = nn.ModuleList()

        def unpack(items):
            for item in items:
                if isinstance(item, (list, tuple)):
                    yield from unpack(item)
                else:
                    yield item

        for module in unpack(modules):
            if isinstance(module, nn.Module):
                self.layers.append(module)
            else:
                self.layers.append(module())

    def forward(self, input):
        for layer in self.layers:
            input = layer(input)

        return input