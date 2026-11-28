function process_utah(sessions, outName, keepTags)
% process_utah.m — Utah-2002: carga, sanea, filtra, segmenta y GUARDA con
% la MISMA estructura que Auckland/Bordeaux:
%   ecg [B x necg x T], emg [B x nemg x T], tag [B x 1],
%   heart.node [Nh x 3], heart.face [Fh x 3],
%   torso.node  [Nt x 3], torso.face  [Ft x 3],
%   necg, nemg, fs
%
% Ejemplos:
%   process_utah([1 2 3 4]);                        % utah_data_all.mat
%   process_utah([1 3], 'utah_data_s1_s3');         % nombre personalizado
%   process_utah([1 2 3], 'utah_data_s1_s3_s2', [1 3]); % solo tags 1 y 3
%
% NOTA SOBRE TAGS:
%   Los tags guardados corresponden al índice de la sesión dentro de ESTA corrida:
%   si llamas process_utah([1 3 4]), los tags serán 1,2,3 (no 1,3,4).
%   keepTags filtra esos valores (p.ej., [1 3]).

    if nargin < 1 || isempty(sessions), sessions = 1:4; end
    if nargin < 2 || isempty(outName)
        if numel(sessions)==4
            outName = 'utah_data_all';
        else
            outName = ['utah_data_s' strjoin(arrayfun(@num2str, sessions,'uni',0),'_')];
        end
    end
    if nargin < 3
        keepTags = [];  % [] => conservar todos
    end
    sessions = sessions(:)';

    % ---------------- Configuración base ----------------
    cfg.baseDir = '/MATLAB Drive/data/Utah-2002-05-15';
    cfg.matDir  = fullfile(cfg.baseDir,'Mats');
    cfg.meshDir = fullfile(cfg.baseDir,'Meshes');
    cfg.fs      = 1024;  % Utah a ~1 kHz

    cfg.filter  = struct( ...
        'detrendDeg',   3, ...   % detrend polinómico por canal
        'sgolayOrder',  5, ...   % orden SG
        'sgolayWindow', 21, ...  % ventana SG (impar)
        'fs',           cfg.fs);

    % R-peaks y ventana QRS (muestras) por sesión (pon los tuyos si difieren)
    cfg.Rpeaks = { ...
        [165,649,1166,1673,2189,2692,3090], ...
        [252,832,1195,1385,1914,2456,3065,3503,4036,4569,5085], ...
        [138,641,1113], ...
        [100,611,1118,1603,2072,2591,3141,3645]};
    cfg.QSpts = {[50,100],[50,100],[50,100],[50,100]};

    % Canales esperados (NO eliminar "malos" aquí para preservar correspondencia geom.)
    cfg.necg = 192;   % BSPM (tanque)
    cfg.nemg = 599;   % HSPM (cage)

    % Validación de sesiones
    sessions = sessions(sessions>=1 & sessions<=4);
    assert(~isempty(sessions),'Sesiones válidas: 1-4');

    nS = numel(sessions);
    segECG = cell(1,nS); segEGM = cell(1,nS);

    % ---------------- Bucle por sesión ----------------
    for k = 1:nS
        s = sessions(k);
        inFile = fullfile(cfg.matDir, sprintf('utah_%d.mat', s));
        D = load(inFile);

        % Utah suele venir como T×C; pasamos a C×T para preproc
        if isfield(D,'dataStruct')
            ecgRAW = D.dataStruct.ecgRAW';   % [Cecg x T]
            egmRAW = D.dataStruct.egmRAW';   % [Cegm x T]
        elseif isfield(D,'ecgRAW') && isfield(D,'egmRAW')
            ecgRAW = D.ecgRAW';  egmRAW = D.egmRAW';
        else
            error('Estructura inesperada en %s', inFile);
        end

        % Aviso si difieren de lo esperado (NO recortamos ni reordenamos)
        warn_dim('ECG', s, size(ecgRAW,1), cfg.necg);
        warn_dim('EGM', s, size(egmRAW,1), cfg.nemg);

        % Saneado básico (mantiene longitudes y correspondencia con geometría)
        ecgRAW = clean_signal(ecgRAW);
        egmRAW = clean_signal(egmRAW);

        % Preprocesado: detrend + Savitzky–Golay (reproducible)
        fECG = preprocessSignal(ecgRAW, cfg.filter);
        fEGM = preprocessSignal(egmRAW, cfg.filter);

        % Segmentación segura alrededor de R-peaks declarados por sesión
        q = struct('peaks',cfg.Rpeaks{s}, 'm',cfg.QSpts{s}(1), 'n',cfg.QSpts{s}(2));
        q.peaks = q.peaks(q.peaks>=1 & q.peaks<=size(ecgRAW,2));
        assert(~isempty(q.peaks), 'No hay R-peaks válidos en sesión %d', s);

        segECG{k} = segmentBeats_safe(fECG, q);  % [B x Cecg x T]
        segEGM{k} = segmentBeats_safe(fEGM, q);  % [B x Cegm x T]
    end

    % ---------------- Igualar T (tiempo) y concatenar ----------------
    targetLen = min( [ cellfun(@(x)size(x,3), segECG), cellfun(@(x)size(x,3), segEGM) ] );
    for k = 1:nS
        segECG{k} = matchLen_edge(segECG{k}, targetLen);
        segEGM{k} = matchLen_edge(segEGM{k}, targetLen);
    end
    ecg = cat(1, segECG{:});   % [B x necg x T]
    emg = cat(1, segEGM{:});   % [B x nemg x T]

    % ---------------- Etiquetas (tags) por sesión ----------------
    % OJO: son 1..nS (índice local en ESTA corrida)
    tag = [];
    for k = 1:nS
        nb = size(segECG{k},1);
        tag = [tag; k*ones(nb,1)]; %#ok<AGROW>
    end

    % ---------------- (Opcional) Filtrar por keepTags ----------------
    if ~isempty(keepTags)
        keepTags = unique(keepTags(:)');
        mask = false(size(tag));
        for t = keepTags
            mask = mask | (tag == t);
        end
        ecg = ecg(mask,:,:);
        emg = emg(mask,:,:);
        tag = tag(mask);
    end

    % ---------------- Limpieza final de la dimensión temporal ----------------
    ecg = clean_time_dim(ecg);
    emg = clean_time_dim(emg);

    % ---------------- Geometrías (cage/tank) → Nx3 y Fx3, 1-based ----------------
    cage = load(fullfile(cfg.meshDir,'cage.mat'));          % espera .node (3xN) y .face (3xF) o similar
    tank = load(fullfile(cfg.meshDir,'tank_192.mat'));

    % Normalizamos a Nx3 y Fx3 (si vienen transpuestos, giramos)
    heart.node = toNx3(getfield_smart(cage,'node'));
    heart.face = toFx3(getfield_smart(cage,'face'));
    torso.node = toNx3(getfield_smart(tank,'pts','node'));
    torso.face = toFx3(getfield_smart(tank,'fac','face'));

    % Chequeos rápidos de índices
    assert(all(heart.face(:) >= 1) & all(heart.face(:) <= size(heart.node,1)), 'Índices fuera de rango en heart.face');
    assert(all(torso.face(:) >= 1) & all(torso.face(:) <= size(torso.node,1)), 'Índices fuera de rango en torso.face');

    % ---------------- Metadatos y tipos ----------------
    necg = size(ecg,2);  nemg = size(emg,2);  fs = cfg.fs;

    % Casteo a single / int32 para consistencia con .mat previos
    ecg = single(ecg);
    emg = single(emg);
    tag = int32(tag);

    info = struct('sessions',sessions, ...
                  'beats_per_session',cellfun(@(x)size(x,1), segECG), ...
                  'sample_rate',fs, ...
                  'target_length',targetLen, ...
                  'filter',cfg.filter, ...
                  'keepTags',keepTags);

    % ---------------- Guardado FINAL con MISMA estructura ----------------
    outFile = fullfile(cfg.baseDir, [outName '.mat']);
    save(outFile, 'ecg','emg','tag','heart','torso','necg','nemg','fs','info','-v7');
    fprintf('✔ Guardado %s con estructura: ecg/emg/tag/heart/torso/necg/nemg/fs\n', outFile);
end

%% ============================== HELPERS =============================== %%
function warn_dim(name, s, c_now, c_exp)
    if c_now ~= c_exp
        warning('[S%d] %s: canales=%d (esperado=%d). Se preserva para mantener correspondencia geométrica.', ...
            s, name, c_now, c_exp);
    end
end

function X = clean_signal(X)
% Interpola NaN/Inf a lo largo del tiempo (dim=2), extremos pegados y resto a 0
    X(~isfinite(X)) = NaN;
    X = fillmissing(X,'linear',2,'EndValues','nearest');
    X = fillmissing(X,'constant',0);
end

function Y = clean_time_dim(Y)
% Para tensores [B x C x T]: interpola en T y rellena extremos, sin NaN
    sz = size(Y);
    Y = reshape(Y, [], sz(3));           % [(B*C) x T]
    Y(~isfinite(Y)) = NaN;
    Y = fillmissing(Y,'linear',2,'EndValues','nearest');
    Y = fillmissing(Y,'constant',0);
    Y = reshape(Y, sz);
end

function Xf = preprocessSignal(X, fcfg)
% X: [C x T] → detrend polinómico + Savitzky–Golay
    [C,T] = size(X);
    Xf = X;
    deg = max(0, round(fcfg.detrendDeg));
    t = (0:T-1)';
    for c = 1:C
        xc = X(c,:).';
        if deg>0
            p = polyfit(t, xc, deg);
            xr = xc - polyval(p, t);
        else
            xr = detrend(xc);
        end
        Xf(c,:) = xr.';
    end
    win = fcfg.sgolayWindow;
    ord = fcfg.sgolayOrder;
    if mod(win,2)==0, win = win+1; end
    if ord >= win, ord = max(1, win-2); end
    Xf = sgolayfilt(Xf.', ord, win).';
end

function seg = segmentBeats_safe(sig, q)
% sig: [C x T] → seg: [B x C x L] con padding por borde y sin NaN
    C = size(sig,1); Ttot = size(sig,2);
    m = q.m; n = q.n; L = m+n+1;
    pk = q.peaks(:).';
    B = numel(pk);
    seg = zeros(B, C, L, 'like', sig);
    for b = 1:B
        p = pk(b);
        left  = max(p - m, 1);
        right = min(p + n, Ttot);
        win = sig(:, left:right);

        if size(win,2) < L
            padR = L - size(win,2);
            win  = padarray(win, [0 padR], 'replicate', 'post');
        end

        win(~isfinite(win)) = NaN;
        win = fillmissing(win,'linear',2,'EndValues','nearest');
        win = fillmissing(win,'constant',0);

        seg(b,:,:) = win;
    end
end

function Y = matchLen_edge(X, targetLen)
% X: [B x C x T] → Y con T=targetLen (recorte/padding por borde)
    [~,~,T] = size(X);
    if T == targetLen
        Y = X;
        return;
    end
    if T > targetLen
        off = floor((T - targetLen)/2);
        idx = (1:targetLen) + off;
        Y = X(:,:, idx);
    else
        pad = targetLen - T;
        left = floor(pad/2); right = pad - left;
        Y = padarray(X,[0 0 left],'replicate','pre');
        Y = padarray(Y,[0 0 right],'replicate','post');
    end
end

function A = toNx3(M)
% Convierte [3 x N] o [N x 3] en [N x 3]
    if size(M,1)==3 && size(M,2)~=3, M = M.'; end
    assert(size(M,2)==3, 'Esperaba Nx3/3xN para node/pts');
    A = double(M);
end

function F = toFx3(M)
% Convierte [3 x F] o [F x 3] en [F x 3], asegurando enteros 1-based
    if size(M,1)==3 && size(M,2)~=3, M = M.'; end
    assert(size(M,2)==3, 'Esperaba Fx3/3xF para face/fac');
    F = double(M);
    if min(F(:))==0, F = F + 1; end   % por si viniera 0-based
    F = round(F);
end

function val = getfield_smart(S, varargin)
% Intenta varios nombres de campo comunes (e.g., 'pts' vs 'node')
    % 1) Buscar directamente en S
    for i = 1:numel(varargin)
        if isfield(S, varargin{i})
            val = S.(varargin{i});
            return;
        end
    end
    % 2) Si S tiene un único substruct, buscar ahí
    fn = fieldnames(S);
    if numel(fn) == 1 && isstruct(S.(fn{1}))
        sub = S.(fn{1});
        for i = 1:numel(varargin)
            if isfield(sub, varargin{i})
                val = sub.(varargin{i});
                return;
            end
        end
    end
    % 3) Si no se encontró nada
    error('Campo no encontrado: %s', strjoin(varargin, ' | '));
end

process_utah([2 4], 'utah2002');