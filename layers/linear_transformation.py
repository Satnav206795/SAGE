import torch
import torch.nn as nn

class LinearTransformation(nn.Module):
    def __init__(self, input_dimensions: int, output_dimensions: int):
        super().__init__()

        self.input_dimensions = input_dimensions
        self.output_dimensions = output_dimensions

        #Matricies
        self.w = nn.Parameter(torch.empty(output_dimensions, input_dimensions))
        nn.init.xavier_uniform_(self.w)

        self.b = nn.Parameter(torch.zeros(output_dimensions))


    def forward(self, input: torch.Tensor) -> torch.Tensor:

        output = input @ self.w.T + self.b #Changed from custom implementaion as it was slow with 3 nested python loops
        return output