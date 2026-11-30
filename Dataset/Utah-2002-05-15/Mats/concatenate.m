% Suponiendo que tienes una lista de los nombres de archivo:
archivos = {'utah_1.mat', 'utah_4.mat'};  
% Inicializar celdas para almacenar datos de todos los archivos
% Inicializar celdas para almacenar datos de todos los archivos
todos_egmRAW = {};
todos_ecgRAW = {};
todos_tagsRAW = {};
todos_egm = {};
todos_egmr = {};
todos_ecg = {};
todos_tags = {};

% Cargar y concatenar datos de todos los archivos
for i = 1:length(archivos)
    archivo = archivos{i};
    dataStruct = load(archivo);
    
    todos_egmRAW{end+1} = dataStruct.dataStruct.egmRAW;
    todos_ecgRAW{end+1} = dataStruct.dataStruct.ecgRAW;
    todos_tagsRAW{end+1} = dataStruct.dataStruct.tagsRAW;
    todos_egm{end+1} = dataStruct.dataStruct.egm;
    
    todos_ecg{end+1} = dataStruct.dataStruct.ecg;
    todos_tags{end+1} = dataStruct.dataStruct.tags;
    todos_egmr{end+1} = dataStruct.dataStruct.egmr;
  
    % Si es el primer archivo, guarda egmr y A
    if i == 1
        A = dataStruct.dataStruct.A;
    end
    
end

% Usar cat para juntar todos los datos
egmRAW = cat(1, todos_egmRAW{:});
ecgRAW = cat(1, todos_ecgRAW{:});
tagsRAW = cat(1, todos_tagsRAW{:});
egm = cat(1, todos_egm{:});
ecg = cat(1, todos_ecg{:});
tags = cat(1, todos_tags{:});
egmr = cat(1, todos_egmr{:});
% Guardar en un nuevo archivo .mat
save('utah_data.mat', 'egmRAW', 'ecgRAW', 'tagsRAW', 'egm', 'ecg', 'tags', 'egmr', 'A');