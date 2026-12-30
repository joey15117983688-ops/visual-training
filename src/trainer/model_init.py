"""Align equal-sized pretrained classifier outputs by semantic class name."""


def align_class_outputs(model, target_names):
    """Avoid inheriting table→ball, ball→white and white→black by numeric index.

    Ultralytics can resize a head when class counts differ. Equal-sized heads
    need an explicit semantic remap. A previously unseen black-ball output uses
    the generic ball output as an object-localization prior before fine-tuning.
    """
    source_names = [model.names[index] for index in range(len(model.names))]
    if source_names == target_names or len(source_names) != len(target_names):
        return False
    aliases = {'billiard_ball':'ball', 'billiards_ball':'ball'}
    source_names = [aliases.get(name,name) for name in source_names]
    indices = []
    for name in target_names:
        source = name if name in source_names else 'ball'
        if source not in source_names:
            raise ValueError('初始模型类别与训练数据不兼容，请选择台球模型')
        indices.append(source_names.index(source))
    import torch
    head = model.model.model[-1]
    with torch.no_grad():
        for branch in head.cv3:
            output = branch[-1]
            weight = output.weight.clone()
            bias = output.bias.clone()
            for target, source in enumerate(indices):
                output.weight[target].copy_(weight[source])
                output.bias[target].copy_(bias[source])
    model.model.names = dict(enumerate(target_names))
    return True
