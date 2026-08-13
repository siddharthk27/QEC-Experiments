import torch
import torch.nn as nn


class MLPDecoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraphConvolution(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_relations: int):
        super().__init__()
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.neighbor_linears = nn.ModuleList(
            nn.Linear(input_dim, output_dim, bias=False)
            for _ in range(num_relations)
        )

    def forward(self, node_features, adjacencies):
        output = self.self_linear(node_features)
        for adjacency, linear in zip(adjacencies, self.neighbor_linears):
            output = output + linear(torch.matmul(adjacency, node_features))
        return output


class GNNDecoder(nn.Module):
    def __init__(self, adjacency: torch.Tensor, coordinates: torch.Tensor):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("coordinates", coordinates)
        input_dim = 1 + coordinates.shape[1]
        num_relations = adjacency.shape[0]
        self.conv1 = GraphConvolution(input_dim, 64, num_relations)
        self.conv2 = GraphConvolution(64, 64, num_relations)
        self.readout = nn.Sequential(
            nn.Linear(coordinates.shape[0] * 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, syndrome):
        node_syndrome = syndrome.new_zeros(
            (syndrome.shape[0], self.coordinates.shape[0])
        )
        node_syndrome[:, : syndrome.shape[1]] = syndrome
        batch_coordinates = self.coordinates.unsqueeze(0).expand(
            syndrome.shape[0], -1, -1
        )
        node_features = torch.cat(
            (node_syndrome.unsqueeze(-1), batch_coordinates), dim=-1
        )
        hidden = torch.relu(self.conv1(node_features, self.adjacency))
        hidden = torch.relu(hidden + self.conv2(hidden, self.adjacency))
        graph_features = hidden.flatten(start_dim=1)
        return self.readout(graph_features).squeeze(-1)
